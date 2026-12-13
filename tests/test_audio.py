"""File streaming, native geometry, resampling and sample alignment."""
from pathlib import Path
from types import SimpleNamespace
import math
import os

import numpy as np
import pytest
import soundfile as sf

from harmochrono import VoiceIsolator
from harmochrono.audio import FULLBAND, WIDEBAND, StreamingResampler, resolve_geometry


@pytest.mark.parametrize("src,dst",[(8000,48000),(48000,16000),(44100,16000),(16000,44100),
                                    (16000,48000),(48000,48000),(24000,16000),(16000,8000)])
def test_filter_chunk_equivalence(src, dst):
    signal = pytest.importorskip("scipy.signal")
    g = math.gcd(src, dst)
    x = np.random.default_rng(0).normal(size=16043).astype("f") * 0.2
    ref = signal.resample_poly(x, dst//g, src//g)
    res = StreamingResampler(src,dst)
    y = np.concatenate([res.push(x[k:k+83]) for k in range(0,len(x),83)]
                       + [res.push(np.empty(0),final=True)])
    assert y.size == math.ceil(x.size*dst/src)
    np.testing.assert_allclose(ref,y,rtol=0,atol=5e-7)
    with pytest.raises(RuntimeError):
        res.push(x)


def test_audio_contract():
    for spec in FULLBAND, WIDEBAND:
        shape = [1,1,spec.n_bins,2]
        inputs = dict(x_in_ri=SimpleNamespace(shape=shape), x_apply_ri=SimpleNamespace(shape=shape),
                      ssm_0=SimpleNamespace(shape=[spec.n_bands,320,4]))
        outputs = dict(delta_ri=SimpleNamespace(shape=[1,spec.n_bins,2]))
        meta = {**vars(spec), "lookahead_frames":"1","block_frames":"1"}
        assert resolve_geometry(meta,{},inputs,outputs,False) == (spec,1)
        for key in ("sample_rate","n_fft","hop_length","n_bands","block_frames"):
            with pytest.raises(ValueError):
                resolve_geometry({**meta,key:"123"}, {}, inputs,outputs,False)
        with pytest.raises(ValueError):
            resolve_geometry(meta,{"lookahead_frames":2},inputs,outputs,False)
        with pytest.raises(ValueError):
            resolve_geometry({"sample_rate":spec.sample_rate},{},inputs,outputs,False)
        if spec == WIDEBAND:
            with pytest.raises(ValueError):
                resolve_geometry({}, {}, inputs,outputs,False)
        else:
            assert resolve_geometry({}, {}, inputs,outputs,False) == (FULLBAND,2)
    np.testing.assert_allclose(WIDEBAND.inverse_envelope(),2/3,rtol=1e-6)


def delayed_identity(spec, block):
    """A deterministic graph substitute for testing the actual file framing."""
    model = VoiceIsolator.__new__(VoiceIsolator)
    model.sample_rate = spec.sample_rate
    model.hop_samples = spec.hop_length
    model.pad_left = spec.pad_left
    model.flush_frames = spec.flush_frames
    model.lookahead_frames = 2
    model.block_frames = block
    model.is_block_mode = block > 1
    def reset():
        model.delay = np.zeros(model.algorithmic_delay_samples, dtype="f")
        model.steps = 0
    def step(x):
        model.steps += 1
        buf = np.concatenate((model.delay,x))
        model.delay = buf[len(x):].copy()
        return buf[:len(x)]
    model.reset = reset
    model.step_block = model.step_10ms = step
    return model


@pytest.mark.parametrize("spec", [FULLBAND, WIDEBAND])
@pytest.mark.parametrize("block", [1, 64])
def test_file_flush_matches_array_state(spec, block):
    model = delayed_identity(spec, block)
    gap = (spec.flush_frames + model.lookahead_frames) * spec.hop_length
    for n in (1, spec.hop_length + 5, 64 * spec.hop_length - gap + 1, 65 * spec.hop_length + 13):
        x = np.linspace(-0.3, 0.4, n, dtype="f")
        expected = model.process_array(x, spec.sample_rate)
        steps = model.steps
        actual = np.concatenate(list(model._stream_blocks((x[:7], x[7:]))))
        np.testing.assert_array_equal(actual, expected)
        assert model.steps == steps


@pytest.mark.parametrize("spec,block",[(FULLBAND,1),(FULLBAND,64),(WIDEBAND,1),(WIDEBAND,64)])
def test_file_boundaries(tmp_path,spec,block):
    model = delayed_identity(spec,block)
    for n in (0,1,159,160,161,19237):
        src, dst = tmp_path/"in.wav", tmp_path/"out.wav"
        x = np.random.default_rng(n).uniform(-.6,.6,size=(n,2)).astype("f")
        sf.write(src,x,spec.sample_rate,subtype="FLOAT")
        r = model.process_file_streaming(src,dst,block_samples=103)
        y,sr = sf.read(dst)
        assert r["output_frames"]==n==len(y) and sr==spec.sample_rate
        np.testing.assert_allclose(y,x.mean(-1),atol=3.1e-5,rtol=0)
    with pytest.raises(ValueError):
        model.process_file_streaming(src,src)
    previous=dst.read_bytes()
    def fail(*args):
        raise IOError("interruption")
    with pytest.raises(IOError):
        model.process_file_streaming(src,dst,progress=fail)
    assert dst.read_bytes()==previous


def test_stream_resampling(tmp_path):
    for f in (8000,16000,24000,44100,48000):
        x = np.random.default_rng(f).normal(0,.07,13019).astype("f")
        src,dst=tmp_path/"in.wav",tmp_path/"out.wav"
        sf.write(src,x,f,subtype="FLOAT")
        model=delayed_identity(WIDEBAND,64)
        model.process_file_streaming(src,dst,block_samples=317)
        y,sr=sf.read(dst)
        assert sr==f and len(y)==len(x)
        z=StreamingResampler(f,16000).push(x,final=True)
        ref=StreamingResampler(16000,f).push(z,final=True)[:len(y)]
        np.testing.assert_allclose(y,ref,atol=3.1e-5,rtol=0)


@pytest.mark.parametrize("guard", [True,False])
def test_onnx_streaming_real_graph(tmp_path,guard):
    path=os.environ.get("HARMOCHRONO_TEST_ONNX")
    if not path:
        pytest.skip("Set HARMOCHRONO_TEST_ONNX for real graph parity")
    iso=VoiceIsolator.from_onnx(path,device="cpu",threads=1,input_gain_guard=guard)
    src,dst=tmp_path/"in.wav",tmp_path/"out.wav"
    x=np.random.default_rng(0).normal(0,.012,5607).astype("f")
    sf.write(src,x,24000,subtype="FLOAT")
    ref=iso.process_array(x,sample_rate=24000)
    iso.process_file_streaming(src,dst,block_samples=937)
    y,sr=sf.read(dst)
    assert sr==24000 and x.shape==y.shape
    np.testing.assert_allclose(ref,y,rtol=0,atol=3.3e-5)
    iso.wet=0.0
    dry=iso.process_array(x,iso.sample_rate)
    np.testing.assert_allclose(x,dry,rtol=0,atol=2e-7)
