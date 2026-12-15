"""Offline LiveKit packet tests, using real rtc.AudioFrame objects."""
import os

import numpy as np
import pytest

from livekit import rtc
from livekit.plugins.harmochrono import BVC
from harmochrono import VoiceIsolator


class Echo:
    is_block_mode = False

    def __init__(self, rate):
        self.sample_rate = rate
        self.hop_samples = rate // 100
        self.frames = 0

    def reset(self):
        self.frames = 0

    def step_10ms(self, x):
        assert len(x) == self.hop_samples
        self.frames += 1
        return x


def frame(x, sr, channels=1):
    data = np.repeat(np.asarray(x, dtype=np.int16), channels).tobytes()
    return rtc.AudioFrame(data=data, sample_rate=sr, num_channels=channels, samples_per_channel=len(x),
                          userdata={"test":True})


def test_routing(monkeypatch):
    used = []
    def load(**kwargs):
        used.append(kwargs)
        return Echo(16000 if kwargs['model_id'].endswith('_16k') else 48000)
    monkeypatch.setattr(VoiceIsolator, "from_pretrained", load)
    BVC()
    BVC(sample_rate=16000, input_gain_guard=True)
    BVC(sample_rate=16000, model="base")
    BVC(sample_rate=48000, model="base_16k")
    assert [r['model_id'] for r in used] == ['pro','pro_16k','base','base_16k']
    assert used[1]['input_gain_guard']


@pytest.mark.parametrize("rate", [8000,16000,24000,48000])
@pytest.mark.parametrize("channels", [1,2])
def test_audio_frames(monkeypatch,rate,channels):
    monkeypatch.setattr(VoiceIsolator, "from_pretrained",lambda **kwargs: Echo(16000))
    proc = BVC(sample_rate=16000)
    def playback():
        out = []
        x = np.arange(rate*2,dtype=np.float32)
        tone = (np.sin(2*np.pi*300*x/rate)*14500).astype(np.int16)
        for k in range(0,len(x),rate//200):
            packet = frame(tone[k:k+rate//200],rate,channels)
            y = proc._process(packet)
            assert y.sample_rate==rate and y.samples_per_channel==len(x[:rate//200])
            assert y.num_channels==channels and y.userdata==packet.userdata
            data = np.frombuffer(y.data, dtype=np.int16).reshape(-1,channels)
            assert np.array_equal(data[:,0],data[:,-1])
            out.append(data[:,0].copy())
        samples = np.concatenate(out)
        assert len(samples)==rate*2 and np.std(samples)>9000
        return samples
    first = playback()
    proc.reset()
    assert np.array_equal(first, playback())
    packet=frame(np.ones(80),8000 if rate!=8000 else 16000)
    proc._process(packet)
    assert proc.isolator.frames<=1
    proc.enabled=False
    assert proc._process(packet) is packet
    proc.enabled=True
    assert proc.isolator.frames==0
    proc._close()
    assert proc._process(packet) is packet


def test_offline_native_model():
    path=os.environ.get('HARMOCHRONO_TEST_NATIVE')
    if not path:
        pytest.skip('Set HARMOCHRONO_TEST_NATIVE for offline integration')
    a=BVC(onnx_path=path,threads=1)
    b=BVC(onnx_path=path,threads=1)
    assert a.isolator.sample_rate==16000
    pcm=np.random.default_rng(89).integers(-1024,1024,1600).astype(np.int16)
    dry_out=a._process(frame(pcm,16000))
    assert np.any(np.frombuffer(dry_out.data,dtype=np.int16))
    assert b.isolator.frame_pos==0 and a.isolator.frame_pos==10
    assert np.array_equal(np.frombuffer(b._process(frame(pcm,16000)).data,dtype=np.int16),
                          np.frombuffer(dry_out.data,dtype=np.int16))


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 44100, 48000])
@pytest.mark.parametrize("native", [16000, 48000])
def test_alternating_packet_lengths(monkeypatch, rate, native):
    """Starting on whole hops must not insert gaps on later short packets."""
    monkeypatch.setattr(VoiceIsolator, "from_pretrained", lambda **kwargs: Echo(native))
    x = np.random.default_rng(113).integers(-6500, 6500, rate).astype(np.int16)

    def play(sizes):
        proc = BVC(sample_rate=native)
        audio = []
        first = 0
        while first < len(x):
            size = sizes[len(audio) % len(sizes)]
            packet = frame(x[first:first + size], rate)
            processed = proc._process(packet)
            audio.append(np.frombuffer(processed.data, dtype=np.int16).copy())
            first += size
        return proc, np.concatenate(audio)

    hop = rate // 100
    steady, standard = play([hop])
    varied, mixed = play([hop * 12, 1, 3, hop - 5, hop, hop + 13, 7])
    np.testing.assert_array_equal(standard, mixed)
    assert varied.buffering_delay_samples == steady.buffering_delay_samples
    if native == rate:
        d = varied.buffering_delay_samples
        np.testing.assert_array_equal(mixed[d:], x[:len(x)-d])
    # A new stream starts a fresh resampling phase and buffer.
    varied.reset()
    assert varied.buffering_delay_samples == 0


@pytest.mark.parametrize("model_env", ["HARMOCHRONO_TEST_NATIVE", "HARMOCHRONO_TEST_ONNX"])
def test_real_graph_dry_timeline_and_rate_switch(model_env):
    """Arbitrary packet boundaries must agree with a single, delayed dry pass."""
    path = os.environ.get(model_env)
    if not path:
        pytest.skip("Provide a local step graph")
    proc = BVC(onnx_path=path, device="cpu", threads=1, suppression_level=0, input_gain_guard=True)
    rng = np.random.default_rng(349)
    for sr in (16000, 8000, 24000, 48000):
        x = rng.integers(-13000, 13000, sr // 4).astype(np.int16)
        outputs = []
        first = 0
        while first < len(x):
            n = int(rng.integers(1, sr // 40))
            out = proc._process(frame(x[first:first+n], sr, 2))
            stereo = np.frombuffer(out.data, dtype=np.int16).reshape(-1, 2)
            np.testing.assert_array_equal(stereo[:,0], stereo[:,1])
            outputs.append(stereo[:,0].copy())
            first += n
        y = np.concatenate(outputs)
        from harmochrono.audio import StreamingResampler
        native = proc.isolator.sample_rate
        elevated = StreamingResampler(sr, native).push(x.astype(np.float32) / 32768, final=True)
        aligned = np.pad(elevated, (proc.isolator.algorithmic_delay_samples, 0))
        down = StreamingResampler(native, sr).push(aligned, final=True)
        expected = np.pad(down, (proc.buffering_delay_samples, 0))[:len(x)]
        assert len(x) == len(y)
        np.testing.assert_allclose(y, np.clip(np.round(expected*32768), -32768, 32767), atol=1, rtol=0)
    proc._close()


def test_speaker_selection(tmp_path):
    import soundfile as sf
    from pathlib import Path

    folder = os.getenv("HARMOCHRONO_TEST_V12")
    if not folder:
        pytest.skip("Set HARMOCHRONO_TEST_V12 to a v1.2 snapshot")
    root = Path(folder)
    reference = tmp_path / "speaker.wav"
    rng = np.random.default_rng(14)
    sf.write(reference, rng.normal(0, .1, 16000), 16000)
    proc = BVC(model="tse_16k", mode="mute", onnx_path=root / "tse_16k/model_int8.onnx",
               encoder_path=root / "speakers/campp_192.onnx", reference=reference, threads=1)
    packet = frame(rng.integers(-3000, 3000, 4800), 48000)
    assert proc.isolator.mode == "mute"
    y = proc._process(packet)
    assert y.samples_per_channel == 4800 and np.any(np.frombuffer(y.data, dtype=np.int16))
    proc._close()
    with pytest.raises(ValueError, match="Enroll"):
        proc.isolator.step_10ms(np.zeros(160))
