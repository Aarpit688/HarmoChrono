"""Preset resolution, CLI and real CPU execution, entirely offline."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from harmochrono import VoiceIsolator, cli, runtime
from harmochrono.audio import preset_config


def test_presets_reject_conflicts():
    cfg = {
        "sample_rate": 48000,
        "n_fft": 2048,
        "models": {
            "base": {"arch_config": {"lookahead_frames": 2}},
            "base_16k": {"sample_rate": 16000, "arch_config": {"lookahead_frames": 1}},
        },
    }
    small = preset_config(cfg, "base_16k", "int8")
    assert small["lookahead_frames"] == 1 and "n_fft" not in small
    assert preset_config(cfg, "base", "block64_fp16")["block_frames"] == 64
    with pytest.raises(ValueError, match="INT4"):
        preset_config(cfg, "base_16k", "int4")
    with pytest.raises(ValueError, match="missing"):
        preset_config(cfg, "pro_16k", "fp32")
    cfg["models"]["base_16k"]["arch_config"]["sample_rate"] = 48000
    with pytest.raises(ValueError, match="sample_rate"):
        preset_config(cfg, "base_16k", "fp32")


def test_invalid_model_result_is_never_written():
    m = VoiceIsolator.__new__(VoiceIsolator)
    m.wet = 1.0
    with pytest.raises(FloatingPointError):
        m._blend(np.ones(1), np.array([np.nan]), None)


@pytest.fixture
def native_path():
    filename = os.environ.get("HARMOCHRONO_TEST_NATIVE")
    if not filename:
        pytest.skip("Set HARMOCHRONO_TEST_NATIVE for a real native model")
    return Path(filename)


def test_fake_hub(monkeypatch, tmp_path, native_path):
    config = {
        "models": {
            "base_16k": {
                "sample_rate": 16000,
                "n_fft": 640,
                "hop_length": 160,
                "n_bands": 30,
                "onnx_files": {"int8": "base_16k/compact.onnx"},
            }
        }
    }
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))
    calls = []

    def get(**kw):
        calls.append((kw["filename"], kw["revision"]))
        return str(cfg if kw["filename"] == "config.json" else native_path)

    monkeypatch.setattr(runtime, "hf_hub_download", get)
    iso = VoiceIsolator.from_pretrained("base_16k", revision="pinned", device="cpu", threads=1)
    assert calls == [("config.json", "pinned"), ("base_16k/compact.onnx", "pinned")]
    assert iso.sample_rate == 16000 and iso.hop_samples == 160
    audio = np.random.default_rng(781).uniform(-0.1, 0.1, 2049).astype("f")
    np.testing.assert_array_equal(iso.process_array(audio), iso.process_array(audio, sample_rate=16000))
    config["models"]["base_16k"]["hop_length"] = 480
    cfg.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="hop_length"):
        VoiceIsolator.from_pretrained("base_16k", device="cpu", threads=1)


def test_cli_clean(native_path, tmp_path, capsys):
    source, output = tmp_path / "input.wav", tmp_path / "output.wav"
    sf.write(source, np.random.default_rng(906).normal(0, 0.02, 1613), 16000)
    args = ["clean", str(source), str(output), "--device", "cpu", "--threads", "1",
            "--onnx", str(native_path), "--progress", "--force-48k", "--input-gain-guard",
            "--attenuation-limit-db", "12"]
    assert cli.main(args) == 0
    assert "100%" in capsys.readouterr().err
    y, rate = sf.read(output)
    assert rate == 48000 and len(y) == 1613 * 3 and np.isfinite(y).all()
    assert np.max(np.abs(y)) > 0
