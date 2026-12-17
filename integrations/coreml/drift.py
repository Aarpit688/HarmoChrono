"""Long-run drift: the SDK on ONNX Runtime vs the SDK on Core ML, each carrying its own state.

Both sides are `MusicSeparator` instances built from the same ONNX graph; one has its session
swapped for Core ML (`sdk_session.use_coreml`), so the SDK does the STFT and every state
update on both. The input is 20 s of stereo audio: 10 s of band-limited noise with a moving
centre "voice", then the 0.8 full-scale 750 Hz tone, then noise again. Reports the SNR of the
Core ML vocals against ONNX Runtime per segment and fails on non-finite output.

    python integrations/coreml/drift.py --onnx model.onnx --mlpackage out/sep_base_48k_fp32.mlpackage
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import snr_db  # noqa: E402
from sdk_session import UNITS, use_coreml  # noqa: E402

SR = 48000


def test_signal(seconds: float = 20.0, seed: int = 5) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal((n, 2))
    # one-pole low-pass per channel for a duller, music-like bed
    bed = np.empty_like(noise)
    acc = np.zeros(2)
    for i in range(n):
        acc = 0.97 * acc + 0.03 * noise[i]
        bed[i] = acc
    bed *= 0.25 / np.std(bed)
    voice = 0.2 * np.sin(2 * np.pi * (220 + 8 * np.sin(2 * np.pi * 4.5 * t)) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.3 * t))
    x = bed + voice[:, None]
    a, b = int(10 * SR), int(12 * SR)
    x[a:b] = 0.8 * np.cos(2 * np.pi * 750 * t[a:b])[:, None]
    segments = []
    for label, start, end in (("", 0, 2 * SR), ("", 2 * SR, a), ("tone ", a, b), ("after tone ", b, n)):
        end = min(end, n)
        if end > start:
            segments.append((f"{label}{start/SR:g}-{end/SR:g} s", start, end))
    return x.astype(np.float32), segments


def edge_errors(reference, candidate):
    """Compare aligned vocals near silence. process_array resets the stream for each case."""
    tone = (0.8 * np.cos(2 * np.pi * 750 * np.arange(15360) / SR)).astype(np.float32)
    opposite = np.column_stack((tone, -tone))
    for name, x in (("silence", np.zeros_like(opposite)), ("opposite phase", opposite)):
        ref, _ = reference.process_array(x, SR)
        got, _ = candidate.process_array(x, SR)
        if ref.shape != x.shape or got.shape != x.shape or not np.isfinite([ref, got]).all():
            raise ValueError(f"Invalid vocals for {name}")
        err = got.astype(np.float64) - ref
        yield name, float(np.max(np.abs(err))), float(np.sqrt(np.mean(err**2)))


def main() -> None:
    from harmochrono.separation import MusicSeparator

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True, type=Path)
    ap.add_argument("--mlpackage", required=True, type=Path)
    ap.add_argument("--units", default="cpu", choices=sorted(UNITS))
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--edge-cases", action="store_true", help="Measure silence and opposite-phase tone errors")
    ap.add_argument("--min-snr", type=float, help="exit 1 if any segment is below this SNR (dB)")
    args = ap.parse_args()
    if not np.isfinite(args.seconds) or args.seconds * SR < 1:
        ap.error("--seconds must cover at least one sample")

    x, segments = test_signal(args.seconds)
    reference = MusicSeparator(args.onnx, threads=4)
    ref_v, _ = reference.process_array(x, SR)
    sep = use_coreml(MusicSeparator(args.onnx, threads=4), args.mlpackage, args.units)
    v, a = sep.process_array(x, SR)  # the SDK raises FloatingPointError on non-finite output
    if v.shape != ref_v.shape or not np.isfinite(v).all() or not np.isfinite(a).all():
        raise SystemExit("FAILED: non-finite or misaligned output")
    print(f"{args.mlpackage.name} on {UNITS[args.units]} vs ONNX Runtime CPU, vocals SNR:")
    worst = float("inf")
    for name, s, e in segments:
        seg = snr_db(ref_v[s:e], v[s:e])
        worst = min(worst, seg)
        print(f"  {name:20} {seg:6.1f} dB")
    print(f"  {'whole ' + format(args.seconds, 'g') + ' s':20} {snr_db(ref_v, v):6.1f} dB"
          f"   (stems sum to the input: max |v + a - x| = {np.max(np.abs(v + a - x)):.1e})")
    if args.edge_cases:
        for name, peak, rms in edge_errors(reference, sep):
            print(f"  {name:20} peak absolute error={peak:.3e} RMS error={rms:.3e}")
    if args.min_snr is not None and worst < args.min_snr:
        raise SystemExit(f"FAILED: worst segment {worst:.1f} dB < {args.min_snr} dB")


if __name__ == "__main__":
    main()
