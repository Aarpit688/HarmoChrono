#!/usr/bin/env python3
"""Export P0 causal state-carry Block-N (B=1,4,8,16) ONNX graphs for Chrome WASM & WebGPU testing.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, 4 threads).
Produces:
  - FP32 state-carry ONNX (for WebGPU `preferredOutputLocation: "gpu-buffer"`, even without shader-f16)
  - FP16 state-carry ONNX (for WebGPU with shader-f16)
  - MatMul/Gemm-only INT8 state-carry ONNX (for WASM SIMD multi-thread CPU execution, zero ConvInteger)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

torch.set_num_threads(4)

# Point HC11_ROOT at the training workspace containing src/ and sdk_11_final/.
ROOT = Path(os.environ["HC11_ROOT"]).expanduser().resolve()
sys.path.insert(0, str(ROOT / "sdk_11_final"))
sys.path.insert(0, str(ROOT / "src"))

import json
from harmochrono.block import HarmoChronoBlockONNX, _attention, _scan
from harmochrono.modeling_torch import HarmoChrono, _cast_selected_inits_fp16, _half_graph, _stamp_onnx
from hc11.track_b_sep import HarmoChronoSep


class HarmoChronoSepBlockONNX(nn.Module):
    """Fixed-size causal Block-B state-carry ONNX wrapper for Stereo Mid/Side Music Sep."""

    def __init__(self, core, frames: int):
        super().__init__()
        self.core = core
        self.frames = int(frames)

    def forward(
        self,
        m_in_ri: torch.Tensor,      # (1, B, 1025, 2)
        s_in_ri: torch.Tensor,      # (1, B, 1025, 2)
        m_apply_ri: torch.Tensor,   # (1, B, 1025, 2)
        s_apply_ri: torch.Tensor,   # (1, B, 1025, 2)
        rope_cos: torch.Tensor,     # (B, head_dim//2)
        rope_sin: torch.Tensor,     # (B, head_dim//2)
        *state: torch.Tensor,
    ):
        m = self.core
        layers = m.num_layers
        z = m._encode_ms(m_in_ri, s_in_ri)  # (1, K, B, D)
        convs, ssms, caches = [], [], []
        i = 2 * layers
        for j, block in enumerate(m.blocks):
            x = z[0]  # (K, B, D)
            if block.has_attn:
                x, kv = _attention(block.t_attn, x, rope_cos, rope_sin, *state[i : i + 3])
                caches.extend(kv)
                i += 3
            x, conv, ssm = _scan(block.t_ssm, x, state[j], state[layers + j], self.frames)
            convs.append(conv)
            ssms.append(ssm)
            z = block._apply_ffn(block.f_hssd(x.unsqueeze(0)))

        raw_vm = m.decoder_vm(z)
        raw_vs = m.decoder_vs(z)
        delta_vm = m._apply_complex_head(raw_vm, m_apply_ri)
        s_mask = m._side_presence_mask(s_apply_ri)
        delta_vs = m._apply_complex_head(raw_vs, s_apply_ri) * s_mask

        if m.dual_head and m.decoder_am is not None and m.decoder_as is not None:
            raw_am = m.decoder_am(z)
            raw_as = m.decoder_as(z)
            vm_hat = m_apply_ri.float() + delta_vm
            vs_hat = s_apply_ri.float() + delta_vs
            am_hat = m_apply_ri.float() + m._apply_complex_head(raw_am, m_apply_ri)
            as_hat = (s_apply_ri.float() + m._apply_complex_head(raw_as, s_apply_ri)) * s_mask
            vm_hat = vm_hat + 0.5 * (m_apply_ri.float() - vm_hat - am_hat)
            vs_hat = (vs_hat + 0.5 * (s_apply_ri.float() - vs_hat - as_hat)) * s_mask
            delta_vm = vm_hat - m_apply_ri.float()
            delta_vs = vs_hat - s_apply_ri.float()

        return (delta_vm, delta_vs, *convs, *ssms, *caches)


def _stamp_sep_onnx(gm: onnx.ModelProto, core, dst: Path, block_frames: int) -> None:
    meta = {
        "sample_rate": str(core.sample_rate),
        "n_fft": str(core.geometry.n_fft),
        "hop_length": str(core.geometry.hop_length),
        "n_bands": str(core.n_bands),
        "lookahead_frames": str(core.lookahead_frames),
        "block_frames": str(block_frames),
    }
    existing = {p.key: p for p in gm.metadata_props}
    for k, v in meta.items():
        if k in existing:
            existing[k].value = v
        else:
            p = gm.metadata_props.add()
            p.key, p.value = k, v
    onnx.save(gm, str(dst))


def _quantize_web_int8(fp32_path: Path, int8_path: Path, protect_pfh: bool = True) -> None:
    gm = onnx.load(str(fp32_path))
    protected = []
    if protect_pfh:
        protected = [
            nd.name
            for nd in gm.graph.node
            if nd.op_type in ("MatMul", "Gemm")
            and ("/decoder" in nd.name or "/encoder" in nd.name)
        ]
    tmp_i8 = int8_path.with_suffix(".tmp_i8.onnx")
    quantize_dynamic(
        str(fp32_path),
        str(tmp_i8),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=protected,
    )
    if protect_pfh:
        _cast_selected_inits_fp16(tmp_i8, int8_path, min_elems=1024)
        tmp_i8.unlink(missing_ok=True)
    else:
        tmp_i8.replace(int8_path)


def export_track_a_blocks(pt_path: Path, tag: str, out_dir: Path, blocks: tuple[int, ...]) -> None:
    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    arch = ck["arch_config"]
    core = HarmoChrono(**arch).eval()
    core.load_state_dict(ck["model_state"], strict=True)

    K = core.n_bands
    L = core.num_layers
    C = core.ssm_inner
    N = core.ssm_state
    Hkv = core.num_kv_heads
    Hd = core.head_dim

    in_names = ["x_in_ri", "x_apply_ri", "rope_cos", "rope_sin"]
    base_states = []
    for i in range(L):
        base_states.append(torch.zeros(K, C, core.conv_pad))
        in_names.append(f"conv_{i}")
    for i in range(L):
        base_states.append(torch.zeros(K, C, N))
        in_names.append(f"ssm_{i}")
    for j, li in enumerate(core.attn_layer_indices):
        w = core.attn_windows[li] - 1
        base_states.append(torch.zeros(K, Hkv, w, Hd))
        base_states.append(torch.zeros(K, Hkv, w, Hd))
        base_states.append(torch.zeros(1, 1, 1, w))
        in_names.extend([f"k_cache_{j}", f"v_cache_{j}", f"kv_valid_{j}"])
    out_names = ["delta_ri"] + ["out_" + n for n in in_names[4:]]

    n_bins = core.geometry.n_bins
    for B in blocks:
        wrapper = HarmoChronoBlockONNX(core, frames=B).eval()
        inputs = (
            torch.zeros(1, B, n_bins, 2),
            torch.zeros(1, B, n_bins, 2),
            torch.ones(B, Hd // 2),
            torch.zeros(B, Hd // 2),
            *base_states,
        )
        fp32_dst = out_dir / f"{tag}_block{B}_fp32.onnx"
        int8_dst = out_dir / f"{tag}_block{B}_int8.onnx"
        with TemporaryDirectory(dir=out_dir) as tmp:
            raw = Path(tmp) / "raw.onnx"
            with torch.no_grad():
                torch.onnx.export(
                    wrapper, inputs, str(raw),
                    input_names=in_names, output_names=out_names,
                    opset_version=17, dynamo=False, do_constant_folding=True,
                )
            gm = onnx.load(str(raw))
            _stamp_onnx(gm, core, fp32_dst, block_frames=B)
            if B >= 4:
                _quantize_web_int8(fp32_dst, int8_dst, protect_pfh=True)
                _stamp_onnx(onnx.load(str(int8_dst)), core, int8_dst, block_frames=B)
            if B in (4, 8):
                fp16_dst = out_dir / f"{tag}_block{B}_fp16.onnx"
                _stamp_onnx(_half_graph(onnx.load(str(fp32_dst))), core, fp16_dst, block_frames=B)
        print(
            f"[SE {tag} B={B}] fp32={fp32_dst.stat().st_size/1048576:.2f}MB"
            + (f" int8={int8_dst.stat().st_size/1048576:.2f}MB" if int8_dst.exists() else ""),
            flush=True,
        )


def export_track_b_blocks(arm: str, tag: str, out_dir: Path, blocks: tuple[int, ...]) -> None:
    base = ROOT / "gpu0" / "track_b" / arm
    run = json.loads((base / "run.json").read_text())
    spec = run["spec"]
    latest = json.loads((base / "checkpoints" / "latest.json").read_text())
    ckpt_p = base / "checkpoints" / latest["file"]
    st = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    core = HarmoChronoSep(
        lookahead_frames=int(spec["lookahead"]),
        dual_head=bool(spec["dual_head"]),
        preset=str(spec.get("preset", "base")),
    )
    core.load_state_dict(st["ema"], strict=True)
    core.eval()
    meta = {"step": int(latest["step"])}
    K = core.n_bands
    L = core.num_layers
    C = core.ssm_inner
    N = core.ssm_state
    Hkv = core.num_kv_heads
    Hd = core.head_dim

    in_names = ["m_in_ri", "s_in_ri", "m_apply_ri", "s_apply_ri", "rope_cos", "rope_sin"]
    base_states = []
    for i in range(L):
        base_states.append(torch.zeros(K, C, core.conv_pad))
        in_names.append(f"conv_{i}")
    for i in range(L):
        base_states.append(torch.zeros(K, C, N))
        in_names.append(f"ssm_{i}")
    for j, li in enumerate(core.attn_layer_indices):
        w = core.attn_windows[li] - 1
        base_states.append(torch.zeros(K, Hkv, w, Hd))
        base_states.append(torch.zeros(K, Hkv, w, Hd))
        base_states.append(torch.zeros(1, 1, 1, w))
        in_names.extend([f"k_cache_{j}", f"v_cache_{j}", f"kv_valid_{j}"])
    out_names = ["delta_vm_ri", "delta_vs_ri"] + ["out_" + n for n in in_names[6:]]

    # Quick mathematical parity check: Block-4 chained 2× == full-seq 8 frames!
    with torch.no_grad():
        g = torch.Generator().manual_seed(42)
        m_seq = torch.randn(1, 8, core.n_bins, 2, generator=g) * 0.1
        s_seq = torch.randn(1, 8, core.n_bins, 2, generator=g) * 0.05
        # Reference full-seq (lookahead=0 check on decoder output alignment)
        la_saved = core.lookahead_frames
        core.lookahead_frames = 0
        dvm_ref, dvs_ref, _, _ = core.forward_spec_ms(m_seq, s_seq)
        core.lookahead_frames = la_saved

        w4 = HarmoChronoSepBlockONNX(core, frames=4).eval()
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, Hd, 2, dtype=torch.float64) / Hd))
        pos = torch.arange(8, dtype=torch.float64)[:, None] * inv_f[None, :]
        rc = torch.cos(pos).float()
        rs = torch.sin(pos).float()
        st = list(base_states)
        out0 = w4(m_seq[:, :4], s_seq[:, :4], m_seq[:, :4], s_seq[:, :4], rc[:4], rs[:4], *st)
        out1 = w4(m_seq[:, 4:], s_seq[:, 4:], m_seq[:, 4:], s_seq[:, 4:], rc[4:], rs[4:], *out0[2:])
        dvm_blk = torch.cat([out0[0], out1[0]], dim=1)
        dvs_blk = torch.cat([out0[1], out1[1]], dim=1)
        err_m = float((dvm_blk - dvm_ref).abs().max())
        err_s = float((dvs_blk - dvs_ref).abs().max())
        print(f"[PARITY {tag} Block-4 vs Full-Seq] max_abs_err M={err_m:.2e} S={err_s:.2e}", flush=True)
        assert err_m < 1e-4 and err_s < 1e-4, f"Parity failed! {err_m}, {err_s}"

    for B in blocks:
        wrapper = HarmoChronoSepBlockONNX(core, frames=B).eval()
        inputs = (
            torch.zeros(1, B, core.n_bins, 2),
            torch.zeros(1, B, core.n_bins, 2),
            torch.zeros(1, B, core.n_bins, 2),
            torch.zeros(1, B, core.n_bins, 2),
            torch.ones(B, Hd // 2),
            torch.zeros(B, Hd // 2),
            *base_states,
        )
        fp32_dst = out_dir / f"{tag}_block{B}_fp32.onnx"
        int8_dst = out_dir / f"{tag}_block{B}_int8.onnx"
        with TemporaryDirectory(dir=out_dir) as tmp:
            raw = Path(tmp) / "raw.onnx"
            with torch.no_grad():
                torch.onnx.export(
                    wrapper, inputs, str(raw),
                    input_names=in_names, output_names=out_names,
                    opset_version=17, dynamo=False, do_constant_folding=True,
                )
            gm = onnx.load(str(raw))
            _stamp_sep_onnx(gm, core, fp32_dst, block_frames=B)
            if B >= 4:
                _quantize_web_int8(fp32_dst, int8_dst, protect_pfh=False)
                _stamp_sep_onnx(onnx.load(str(int8_dst)), core, int8_dst, block_frames=B)
            if B in (4, 8):
                fp16_dst = out_dir / f"{tag}_block{B}_fp16.onnx"
                _stamp_sep_onnx(_half_graph(onnx.load(str(fp32_dst))), core, fp16_dst, block_frames=B)
        print(
            f"[SEP {tag} B={B} step={meta['step']}] fp32={fp32_dst.stat().st_size/1048576:.2f}MB"
            + (f" int8={int8_dst.stat().st_size/1048576:.2f}MB" if int8_dst.exists() else ""),
            flush=True,
        )


if __name__ == "__main__":
    out_dir = ROOT / "tmp" / "p0_blocks"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "se_base_48k_block16_int8.onnx").exists():
        export_track_a_blocks(ROOT / "hf_release_staging_v12/base_16k/model.pt", "se_base_16k", out_dir, (1, 4, 8, 16))
        export_track_a_blocks(ROOT / "hf_release_staging_v12/base/model.pt", "se_base_48k", out_dir, (4, 8, 16))
    export_track_b_blocks("sep_b6_base_l2_roformer_v2", "sep_base_48k", out_dir, (1, 4, 8, 16))
    print("ALL P0 BLOCK EXPORTS COMPLETE!", flush=True)
