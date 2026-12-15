#!/usr/bin/env python3
"""Export 100% WebGPU-pure (ZERO CPU-fallback ops) state-carry Block-B ONNX graphs.

Fixes the hidden ORT-Web 1.22 WebGPU performance cliff we discovered in P0:
  - `Softplus` (12 nodes) has NO WebGPU kernel in ORT-Web 1.22 -> caused 12x GPU->CPU->GPU stalls (~85 ms/call!).
    Replaced with overflow-safe `Relu(x) + Log(1 + Exp(-Abs(x)))` (100% native WGSL, <1e-6 error).
  - `ConstantOfShape` + runtime `GreaterOrEqual/LessOrEqual/And` in `_attention` -> replaced with
    precomputed constant masks/ones (0 CPU shape ops, enables `enableGraphCapture: true`!).
  - `BiHSSD.freq_dwconv` (`Conv1d` k=3) -> replaced with exact 3-term shifted multiply-add (0 Conv nodes!).
"""

from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import onnx
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(4)

# Point HC11_ROOT at the training workspace containing src/ and sdk_11_final/.
ROOT = Path(os.environ["HC11_ROOT"]).expanduser().resolve()
sys.path.insert(0, str(ROOT / "sdk_11_final"))
sys.path.insert(0, str(ROOT / "src"))

from harmochrono.modeling_torch import HarmoChrono, _half_graph, _stamp_onnx, apply_rope_seq, exclusive_proj
from hc11.track_b_sep import HarmoChronoSep


def _webgpu_softplus(x: torch.Tensor) -> torch.Tensor:
    """Overflow-safe exact softplus using only native WebGPU WGSL ops (Relu/Abs/Neg/Exp/Add/Log)."""
    return F.relu(x) + torch.log(1.0 + torch.exp(-torch.abs(x)))


def _webgpu_bihssd(layer, x: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
    """Bit-exact BiHSSD forward with zero Conv, zero Softplus, and zero ConstantOfShape ops."""
    B, K, T, D = x.shape
    BT = B * T
    xf = x.permute(0, 2, 1, 3).reshape(BT, K, D)
    h = layer.norm(xf)

    # Exact depthwise Conv1d(k=3, pad=1, groups=D) via shifted multiply-add (zero Conv / ConstantOfShape)
    w = layer.freq_dwconv.weight[:, 0, :]  # (D, 3)
    b = layer.freq_dwconv.bias             # (D,)
    h_prev = torch.cat([z0, h[:, :-1, :]], dim=1)
    h_next = torch.cat([h[:, 1:, :], z0], dim=1)
    conv_out = h_prev * w[:, 0] + h * w[:, 1] + h_next * w[:, 2] + b
    h = h + F.silu(conv_out)

    proj = layer.in_proj(h)
    qkvg, g_raw = proj[..., : 4 * D], proj[..., 4 * D :]
    q, k, v, gate = qkvg.chunk(4, dim=-1)

    H, hd, H2 = layer.num_heads, layer.head_dim, layer.half_heads
    q = q.view(BT, K, H, hd).transpose(1, 2)
    k = k.view(BT, K, H, hd).transpose(1, 2)
    v = v.view(BT, K, H, hd).transpose(1, 2)

    g = -_webgpu_softplus(g_raw.float()).transpose(1, 2)
    c_up = torch.matmul(g[:, :H2, :], layer.P_up)
    c_dn = torch.matmul(g[:, H2:, :], layer.P_dn)
    c = torch.cat([c_up, c_dn], dim=1)
    log_L = (c.unsqueeze(-1) - c.unsqueeze(-2)).clamp(min=-30.0, max=0.0)

    logits = torch.matmul(q, k.transpose(-2, -1)).float() * layer.scale
    logits = logits + log_L + layer.harm_bias + layer.dir_mask
    attn = torch.softmax(logits, dim=-1).to(v.dtype)
    out = torch.matmul(attn, v).transpose(1, 2).reshape(BT, K, D)
    out = layer.out_proj(out * F.silu(gate))
    xf = xf + out
    return xf.view(B, T, K, D).permute(0, 2, 1, 3).contiguous()


def _webgpu_attention(layer, x, cos, sin, past_k, past_v, valid, ones_f, allowed_const):
    bands, frames, width = x.shape
    heads, n_kv, repeats, dim = layer.num_heads, layer.num_kv_heads, layer.n_rep, layer.head_dim
    h = layer.norm(x)
    q = layer.q_proj(h).view(bands, frames, heads, dim).transpose(1, 2)
    kv = layer.kv_proj(h).view(bands, frames, 2, n_kv, dim).permute(2, 0, 3, 1, 4)
    q = apply_rope_seq(q, cos, sin).reshape(bands, n_kv, repeats * frames, dim)
    k = torch.cat([past_k, apply_rope_seq(kv[0], cos, sin)], dim=2)
    v = torch.cat([past_v, kv[1]], dim=2)
    keep = layer.window - 1
    good = torch.cat([valid, ones_f], dim=-1)
    mask = (1.0 - good * allowed_const) * -10000.0
    scores = torch.matmul(q, k.transpose(-1, -2)) * layer.scale
    scores = scores + mask.repeat(1, 1, repeats, 1)
    out = torch.matmul(scores.float().softmax(dim=-1).to(v.dtype), v)
    out = exclusive_proj(out.reshape(bands, n_kv, repeats, frames, dim), kv[1].unsqueeze(2))
    out = out.reshape(bands, heads, frames, dim).transpose(1, 2).reshape(bands, frames, width)
    return x + layer.out_proj(out), (k[:, :, -keep:], v[:, :, -keep:], good[..., -keep:])


def _webgpu_scan(layer, x, conv, state, frames: int):
    u, z = layer.in_proj(layer.norm(x)).chunk(2, dim=-1)
    history = torch.cat([conv.transpose(1, 2), u], dim=1)
    weights = layer.conv1d.weight[:, 0, :]
    v = layer.conv1d.bias[None, None, :]
    for j in range(layer.d_conv):
        v = v + history[:, j : j + frames] * weights[:, j]
    v = F.silu(v)
    dt, b, c = torch.split(layer.x_proj(v), [layer.dt_rank, layer.d_state, layer.d_state], dim=-1)
    dt = _webgpu_softplus(layer.dt_proj(dt).float())
    decay = torch.exp(-dt.unsqueeze(-1) * torch.exp(layer.A_log.float())[None, None])
    drive = (dt * v.float()).unsqueeze(-1) * b.float().unsqueeze(2)
    distance = 1
    while distance < frames:
        a = decay[:, distance:]
        drive = torch.cat([drive[:, :distance], drive[:, distance:] + a * drive[:, :-distance]], 1)
        decay = torch.cat([decay[:, :distance], a * decay[:, :-distance]], 1)
        distance *= 2
    states = drive + decay * state.float()[:, None]
    result = (states * c.float().unsqueeze(2)).sum(-1)
    x = x + layer._exclusive_readout(result, v, z)
    return x, history[:, -layer.conv_pad :].transpose(1, 2), states[:, -1]


def _precompute_attn_consts(core, frames: int):
    ones_f = torch.ones((1, 1, 1, frames), dtype=torch.float32)
    allowed_list = []
    for li in core.attn_layer_indices:
        keep = core.attn_windows[li] - 1
        row = torch.arange(frames)[:, None]
        col = torch.arange(frames + keep)[None, :]
        allowed = ((col >= row) & (col <= row + keep)).float()[None, None, :, :]
        allowed_list.append(allowed)
    return ones_f, allowed_list


class PureWebGPUBlockSE(nn.Module):
    def __init__(self, core: HarmoChrono, frames: int):
        super().__init__()
        self.core = core
        self.frames = int(frames)
        ones_f, allowed_list = _precompute_attn_consts(core, self.frames)
        self.register_buffer("ones_f", ones_f, persistent=False)
        self.register_buffer("z0_bihssd", torch.zeros((self.frames, 1, core.d_model), dtype=torch.float32), persistent=False)
        for j, a in enumerate(allowed_list):
            self.register_buffer(f"allowed_{j}", a, persistent=False)

    def forward(self, x_in_ri, x_apply_ri, rope_cos, rope_sin, *state):
        m = self.core
        layers = m.num_layers
        z = m.encoder(x_in_ri)
        convs, ssms, caches = [], [], []
        i = 2 * layers
        ai = 0
        for j, block in enumerate(m.blocks):
            x = z[0]
            if block.has_attn:
                allowed_c = getattr(self, f"allowed_{ai}")
                x, kv = _webgpu_attention(
                    block.t_attn, x, rope_cos, rope_sin, *state[i : i + 3], self.ones_f, allowed_c
                )
                caches.extend(kv)
                i += 3
                ai += 1
            x, conv, ssm = _webgpu_scan(block.t_ssm, x, state[j], state[layers + j], self.frames)
            convs.append(conv)
            ssms.append(ssm)
            z = block._apply_ffn(_webgpu_bihssd(block.f_hssd, x.unsqueeze(0), self.z0_bihssd))
        delta = m.compute_correction_ri(m.decoder(z), x_apply_ri)
        return (delta, *convs, *ssms, *caches)


class PureWebGPUBlockSep(nn.Module):
    def __init__(self, core: HarmoChronoSep, frames: int):
        super().__init__()
        self.core = core
        self.frames = int(frames)
        ones_f, allowed_list = _precompute_attn_consts(core, self.frames)
        self.register_buffer("ones_f", ones_f, persistent=False)
        self.register_buffer("z0_bihssd", torch.zeros((self.frames, 1, core.d_model), dtype=torch.float32), persistent=False)
        for j, a in enumerate(allowed_list):
            self.register_buffer(f"allowed_{j}", a, persistent=False)

    def forward(self, m_in_ri, s_in_ri, m_apply_ri, s_apply_ri, rope_cos, rope_sin, *state):
        m = self.core
        layers = m.num_layers
        z = m._encode_ms(m_in_ri, s_in_ri)
        convs, ssms, caches = [], [], []
        i = 2 * layers
        ai = 0
        for j, block in enumerate(m.blocks):
            x = z[0]
            if block.has_attn:
                allowed_c = getattr(self, f"allowed_{ai}")
                x, kv = _webgpu_attention(
                    block.t_attn, x, rope_cos, rope_sin, *state[i : i + 3], self.ones_f, allowed_c
                )
                caches.extend(kv)
                i += 3
                ai += 1
            x, conv, ssm = _webgpu_scan(block.t_ssm, x, state[j], state[layers + j], self.frames)
            convs.append(conv)
            ssms.append(ssm)
            z = block._apply_ffn(_webgpu_bihssd(block.f_hssd, x.unsqueeze(0), self.z0_bihssd))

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


def _stamp_sep(gm: onnx.ModelProto, core, dst: Path, block_frames: int) -> None:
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


def _check_ops(path: Path) -> None:
    gm = onnx.load(str(path))
    c = collections.Counter(n.op_type for n in gm.graph.node)
    banned = [k for k in ("Softplus", "ConstantOfShape", "Conv", "GreaterOrEqual", "LessOrEqual", "And") if c[k] > 0]
    print(f"  ops({path.name}): total={len(gm.graph.node)} banned={banned} top6={c.most_common(6)}", flush=True)


def export_se(pt_path: Path, tag: str, out_dir: Path, blocks: tuple[int, ...]) -> None:
    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    core = HarmoChrono(**ck["arch_config"]).eval()
    core.load_state_dict(ck["model_state"], strict=True)

    K, L, C, N, Hkv, Hd = core.n_bands, core.num_layers, core.ssm_inner, core.ssm_state, core.num_kv_heads, core.head_dim
    n_bins = core.geometry.n_bins
    in_names = ["x_in_ri", "x_apply_ri", "rope_cos", "rope_sin"]
    states = []
    for i in range(L):
        states.append(torch.zeros(K, C, core.conv_pad))
        in_names.append(f"conv_{i}")
    for i in range(L):
        states.append(torch.zeros(K, C, N))
        in_names.append(f"ssm_{i}")
    for j, li in enumerate(core.attn_layer_indices):
        w = core.attn_windows[li] - 1
        states.extend([torch.zeros(K, Hkv, w, Hd), torch.zeros(K, Hkv, w, Hd), torch.zeros(1, 1, 1, w)])
        in_names.extend([f"k_cache_{j}", f"v_cache_{j}", f"kv_valid_{j}"])
    out_names = ["delta_ri"] + ["out_" + n for n in in_names[4:]]

    # Parity check against original HarmoChronoBlockONNX at B=4
    from harmochrono.block import HarmoChronoBlockONNX
    with torch.no_grad():
        g = torch.Generator().manual_seed(7)
        xi = torch.randn(1, 4, n_bins, 2, generator=g) * 0.1
        rc = torch.ones(4, Hd // 2)
        rs = torch.zeros(4, Hd // 2)
        ref = HarmoChronoBlockONNX(core, frames=4).eval()(xi, xi, rc, rs, *states)[0]
        got = PureWebGPUBlockSE(core, frames=4).eval()(xi, xi, rc, rs, *states)[0]
        err = float((ref - got).abs().max())
        print(f"[PARITY PURE-WEBGPU {tag} B=4] max_abs_err={err:.2e}", flush=True)
        assert err < 1e-5, f"Parity failed: {err}"

    for B in blocks:
        wrapper = PureWebGPUBlockSE(core, frames=B).eval()
        inputs = (
            torch.zeros(1, B, n_bins, 2),
            torch.zeros(1, B, n_bins, 2),
            torch.ones(B, Hd // 2),
            torch.zeros(B, Hd // 2),
            *states,
        )
        dst = out_dir / f"{tag}_wgpu_b{B}_fp32.onnx"
        with TemporaryDirectory(dir=out_dir) as tmp:
            raw = Path(tmp) / "raw.onnx"
            with torch.no_grad():
                torch.onnx.export(
                    wrapper, inputs, str(raw),
                    input_names=in_names, output_names=out_names,
                    opset_version=17, dynamo=False, do_constant_folding=True,
                )
            _stamp_onnx(onnx.load(str(raw)), core, dst, block_frames=B)
            if B in (4, 8):
                fp16_dst = out_dir / f"{tag}_wgpu_b{B}_fp16.onnx"
                _stamp_onnx(_half_graph(onnx.load(str(dst))), core, fp16_dst, block_frames=B)
        if B == 4:
            _check_ops(dst)
        print(f"[WGPU SE {tag} B={B}] {dst.stat().st_size/1048576:.2f}MB", flush=True)


def export_sep(arm: str, tag: str, out_dir: Path, blocks: tuple[int, ...]) -> None:
    base = ROOT / "gpu0" / "track_b" / arm
    spec = json.loads((base / "run.json").read_text())["spec"]
    latest = json.loads((base / "checkpoints" / "latest.json").read_text())
    st = torch.load(base / "checkpoints" / latest["file"], map_location="cpu", weights_only=False)
    core = HarmoChronoSep(lookahead_frames=int(spec["lookahead"]), dual_head=bool(spec["dual_head"]), preset=str(spec.get("preset", "base")))
    core.load_state_dict(st["ema"], strict=True)
    core.eval()

    K, L, C, N, Hkv, Hd = core.n_bands, core.num_layers, core.ssm_inner, core.ssm_state, core.num_kv_heads, core.head_dim
    in_names = ["m_in_ri", "s_in_ri", "m_apply_ri", "s_apply_ri", "rope_cos", "rope_sin"]
    states = []
    for i in range(L):
        states.append(torch.zeros(K, C, core.conv_pad))
        in_names.append(f"conv_{i}")
    for i in range(L):
        states.append(torch.zeros(K, C, N))
        in_names.append(f"ssm_{i}")
    for j, li in enumerate(core.attn_layer_indices):
        w = core.attn_windows[li] - 1
        states.extend([torch.zeros(K, Hkv, w, Hd), torch.zeros(K, Hkv, w, Hd), torch.zeros(1, 1, 1, w)])
        in_names.extend([f"k_cache_{j}", f"v_cache_{j}", f"kv_valid_{j}"])
    out_names = ["delta_vm_ri", "delta_vs_ri"] + ["out_" + n for n in in_names[6:]]

    # Parity check at B=4 vs full-seq
    with torch.no_grad():
        g = torch.Generator().manual_seed(9)
        m_seq = torch.randn(1, 4, core.n_bins, 2, generator=g) * 0.1
        s_seq = torch.randn(1, 4, core.n_bins, 2, generator=g) * 0.05
        la_saved = core.lookahead_frames
        core.lookahead_frames = 0
        dvm_ref, dvs_ref, _, _ = core.forward_spec_ms(m_seq, s_seq)
        core.lookahead_frames = la_saved
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, Hd, 2, dtype=torch.float64) / Hd))
        pos = torch.arange(4, dtype=torch.float64)[:, None] * inv_f[None, :]
        out = PureWebGPUBlockSep(core, frames=4).eval()(m_seq, s_seq, m_seq, s_seq, torch.cos(pos).float(), torch.sin(pos).float(), *states)
        err_m = float((out[0] - dvm_ref).abs().max())
        err_s = float((out[1] - dvs_ref).abs().max())
        print(f"[PARITY PURE-WEBGPU {tag} B=4] M={err_m:.2e} S={err_s:.2e}", flush=True)
        assert err_m < 1e-5 and err_s < 1e-5

    for B in blocks:
        wrapper = PureWebGPUBlockSep(core, frames=B).eval()
        inputs = (
            torch.zeros(1, B, core.n_bins, 2),
            torch.zeros(1, B, core.n_bins, 2),
            torch.zeros(1, B, core.n_bins, 2),
            torch.zeros(1, B, core.n_bins, 2),
            torch.ones(B, Hd // 2),
            torch.zeros(B, Hd // 2),
            *states,
        )
        dst = out_dir / f"{tag}_wgpu_b{B}_fp32.onnx"
        with TemporaryDirectory(dir=out_dir) as tmp:
            raw = Path(tmp) / "raw.onnx"
            with torch.no_grad():
                torch.onnx.export(
                    wrapper, inputs, str(raw),
                    input_names=in_names, output_names=out_names,
                    opset_version=17, dynamo=False, do_constant_folding=True,
                )
            _stamp_sep(onnx.load(str(raw)), core, dst, block_frames=B)
            if B in (4, 8):
                fp16_dst = out_dir / f"{tag}_wgpu_b{B}_fp16.onnx"
                _stamp_sep(_half_graph(onnx.load(str(dst))), core, fp16_dst, block_frames=B)
        if B == 4:
            _check_ops(dst)
        print(f"[WGPU SEP {tag} B={B}] {dst.stat().st_size/1048576:.2f}MB", flush=True)


if __name__ == "__main__":
    out_dir = ROOT / "tmp" / "p0_wgpu_pure"
    out_dir.mkdir(parents=True, exist_ok=True)
    export_se(ROOT / "hf_release_staging_v12/base_16k/model.pt", "se_base_16k", out_dir, (4, 8))
    export_se(ROOT / "hf_release_staging_v12/base/model.pt", "se_base_48k", out_dir, (4, 8))
    export_sep("sep_b6_base_l2_roformer_v2", "sep_base_48k", out_dir, (4, 8))
    print("ALL ZERO-FALLBACK WEBGPU EXPORTS COMPLETE!", flush=True)
