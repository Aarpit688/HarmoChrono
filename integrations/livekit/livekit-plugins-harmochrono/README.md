# HarmoChrono for LiveKit Agents

This development build processes audio locally and returns one frame per input frame. Install the SDK and plugin from the same checkout. Use a step model with 10 ms hops. The processor rejects block models.

```bash
# From the project root
python -m pip install . ./integrations/livekit/livekit-plugins-harmochrono
```

## Configure the stream

```python
from livekit.plugins import harmochrono

# Use a local, metadata-stamped native model.
processor = harmochrono.BVC(
    onnx_path="/path/to/step/model_int8.onnx",
    sample_rate=16000,
    device="cpu",
    threads=4,
    suppression_level=100,
)
```

With no arguments, `BVC()` keeps the Pro 48 kHz default. Setting `sample_rate=16000` asks the model repository for `pro_16k`. Supply a local file if the repository lacks that preset. An explicit model such as `model="base"` overrides rate-based selection. An explicit `onnx_path` takes priority over both.

The stream accepts mono and multichannel frames, downmixes to mono and returns that sound on each original channel. At a rate change, the processor resets the resampler and isolation state. Use one instance per stream and call `reset()` between calls.

## Heavy SE and Voice Lock

```python
clean = harmochrono.BVC(model="se_base_48k")
lock = harmochrono.BVC(model="tse_16k", mode="keep", reference="speaker.wav")
```

Choose `mute` to suppress the reference voice or `neutral` for all voices. For fully offline enrollment, specify both `onnx_path` and `encoder_path`. Each processor owns one speaker reference for its lifetime. Create a new processor when the target changes. Music separation returns two stereo tracks and uses the SDK's separate file and stream API.

## Timing and controls

- Read `processor.isolator.algorithmic_delay_ms` for the model delay.
- After the first packet, `processor.buffering_delay_samples` reports a fixed delay at the transport rate. It covers the input and output filter history and up to one further hop for irregular packet lengths. The delay is 159 samples for a native 16 kHz stream and 479 samples for native 48 kHz.
- Add the input packet arrival time and actual processing time to estimate when a caller hears the output. Benchmark on the intended CPU.
- `input_gain_guard` defaults to `False`. When enabled it uses previous hops to adjust input level and compensates that gain at the output. `attenuation_limit_db` defaults to `None` and limits the wet mix when set. More dry audio can also let a second speaker through.
- The model uses acoustic cues to select foreground speech. It cannot authenticate a speaker or guarantee that a particular voice is retained.

## Licenses

- Plugin and runtime code use **Apache-2.0**
- Pretrained HarmoChrono weights (`VoVanPhuc/HarmoChrono`) use **CC-BY-NC-SA-4.0** (research / non-commercial. Contact authors for commercial licensing).
