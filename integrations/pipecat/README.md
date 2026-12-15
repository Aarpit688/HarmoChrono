# Pipecat audio filter

Install from the repository root with `python -m pip install ".[pipecat]"`. Run the following code from this checkout or include the adapter module in your application.

```python
from integrations.pipecat.harmochrono_filter import HarmoChronoAudioFilter

clean = HarmoChronoAudioFilter(model_id="se_base_48k")
lock = HarmoChronoAudioFilter(model_id="tse_16k", reference="speaker.wav", mode="keep")
```

Pass one filter as `audio_in_filter` on your transport. Use one instance per stream. The filter handles mono 16-bit PCM and maintains the resampler phase between transport packets. It may buffer a partial 10 ms hop. Use the Python stereo API for music.

Use the single-frame INT8 variant on CPU. For offline Voice Lock, add `onnx_path` and `encoder_path` pointing to the local TSE and CAM++ files. The reference should contain one clear voice. Neutral mode needs no reference.
