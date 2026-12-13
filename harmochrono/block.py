"""Fixed-size state-carry ONNX export for file and offline browser processing."""
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .modeling_torch import _half_graph, _stamp_onnx, apply_rope_seq, exclusive_proj
else:
    from modeling_torch import _half_graph, _stamp_onnx, apply_rope_seq, exclusive_proj


def _attention(layer, x, cos, sin, past_k, past_v, valid):
    bands, frames, width = x.shape
    heads, n_kv, repeats, dim = layer.num_heads, layer.num_kv_heads, layer.n_rep, layer.head_dim
    h = layer.norm(x)
    q = layer.q_proj(h).view(bands, frames, heads, dim).transpose(1, 2)
    kv = layer.kv_proj(h).view(bands, frames, 2, n_kv, dim).permute(2, 0, 3, 1, 4)
    q = apply_rope_seq(q, cos, sin).reshape(bands, n_kv, repeats * frames, dim)
    k = torch.cat([past_k, apply_rope_seq(kv[0], cos, sin)], dim=2)
    v = torch.cat([past_v, kv[1]], dim=2)
    keep = layer.window - 1
    good = torch.cat([valid, valid.new_ones((1, 1, 1, frames))], dim=-1)
    # Columns start at -keep. Each row sees exactly window positions.
    row = torch.arange(frames, device=x.device)[:, None]
    col = torch.arange(frames + keep, device=x.device)[None, :]
    allowed = ((col >= row) & (col <= row + keep)).to(x.dtype)
    mask = (1.0 - good * allowed[None, None, :, :]) * -10000.0
    scores = torch.matmul(q, k.transpose(-1, -2)) * layer.scale
    scores = scores + mask.repeat(1, 1, repeats, 1)
    out = torch.matmul(scores.float().softmax(dim=-1).to(v.dtype), v)
    out = exclusive_proj(out.reshape(bands, n_kv, repeats, frames, dim), kv[1].unsqueeze(2))
    out = out.reshape(bands, heads, frames, dim).transpose(1, 2).reshape(bands, frames, width)
    return x + layer.out_proj(out), (k[:, :, -keep:], v[:, :, -keep:], good[..., -keep:])


def _scan(layer, x, conv, state, frames):
    u, z = layer.in_proj(layer.norm(x)).chunk(2, dim=-1)
    history = torch.cat([conv.transpose(1, 2), u], dim=1)
    weights = layer.conv1d.weight[:, 0, :]
    v = layer.conv1d.bias[None, None, :]
    for j in range(layer.d_conv):
        v = v + history[:, j:j+frames] * weights[:, j]
    v = F.silu(v)
    dt, b, c = torch.split(layer.x_proj(v), [layer.dt_rank, layer.d_state, layer.d_state], dim=-1)
    dt = F.softplus(layer.dt_proj(dt).float())
    decay = torch.exp(-dt.unsqueeze(-1) * torch.exp(layer.A_log.float())[None, None])
    drive = (dt * v.float()).unsqueeze(-1) * b.float().unsqueeze(2)
    # Compose (a,b): h -> a*h+b by doubling the prefix length on each pass.
    distance = 1
    while distance < frames:
        a = decay[:, distance:]
        drive = torch.cat([drive[:, :distance], drive[:, distance:] + a * drive[:, :-distance]], 1)
        decay = torch.cat([decay[:, :distance], a * decay[:, :-distance]], 1)
        distance *= 2
    states = drive + decay * state.float()[:, None]
    result = (states * c.float().unsqueeze(2)).sum(-1)
    x = x + layer._exclusive_readout(result, v, z)
    return x, history[:, -layer.conv_pad:].transpose(1, 2), states[:, -1]


class HarmoChronoBlockONNX(nn.Module):
    def __init__(self, core, frames=64):
        super().__init__()
        self.core = core
        self.frames = frames

    def forward(self, x_in_ri, x_apply_ri, rope_cos, rope_sin, *state):
        m = self.core
        layers = m.num_layers
        z = m.encoder(x_in_ri)
        convs, ssms, caches = [], [], []
        i = 2 * layers
        for j, block in enumerate(m.blocks):
            x = z[0]
            if block.has_attn:
                x, kv = _attention(block.t_attn, x, rope_cos, rope_sin, *state[i:i+3])
                caches.extend(kv)
                i += 3
            x, conv, ssm = _scan(block.t_ssm, x, state[j], state[layers+j], self.frames)
            convs.append(conv)
            ssms.append(ssm)
            z = block._apply_ffn(block.f_hssd(x.unsqueeze(0)))
        delta = m.compute_correction_ri(m.decoder(z), x_apply_ri)
        return (delta, *convs, *ssms, *caches)


def export_block64(core, out_dir: Path, prefix: str, step_inputs, input_names):
    model = HarmoChronoBlockONNX(core).eval()
    inputs = (
        step_inputs[0].repeat(1, 64, 1, 1),
        step_inputs[1].repeat(1, 64, 1, 1),
        step_inputs[2].repeat(64, 1),
        step_inputs[3].repeat(64, 1),
        *step_inputs[4:],
    )
    outputs = ["delta_ri"] + ["out_" + name for name in input_names[4:]]
    dst = out_dir / f"{prefix}_block64_fp16.onnx"
    with TemporaryDirectory(dir=out_dir) as tmp:
        fp32 = Path(tmp) / "block.onnx"
        torch.onnx.export(model, inputs, str(fp32), input_names=input_names, output_names=outputs,
                          opset_version=17, dynamo=False, do_constant_folding=True)
        graph = _half_graph(onnx.load(str(fp32)))
        _stamp_onnx(graph, core, dst, block_frames=64)
    return dst
