# HarmoChrono media kit

[![Play the 1:08 HarmoChrono Studio demo](preview.png)](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@2207c399edbf818e5782fa1e91decdc3b2c8cbbb/media-kit/demo.mp4)

**[Open the video](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@2207c399edbf818e5782fa1e91decdc3b2c8cbbb/media-kit/demo.mp4)** · [Download the cover](preview.png?raw=true) · [Try your own audio in the browser](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)

Turn on sound to compare the same passage across three tools. The MP4 includes chapter markers.

| Start | Tool | What to listen for |
|---|---|---|
| 0:00 | Voice Clean | Compare three recordings with the original Pro INT8 output. |
| 0:25 | Voice Lock | Hear speaker A alone, then two Vietnamese voices together. Keep A at 0:32.8, mute A at 0:37.6 and hear both at 0:42.4. |
| 0:47.2 | Music Splitter | Hear the full mix, isolated vocals at 0:51.2, karaoke at 0:55.2 and a custom mix at 0:59.2. |

Voice Lock uses the [Vietnamese overlap sample](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU/tree/c3db7959a63a20c42af6e5cd3faa43c6b1ccce6b/presets) and a 5-second speaker reference. Music Splitter uses “Mallory” by The Mountaineering Club. The four music comparisons use the same 2.10–6.10 s excerpt. The custom mix keeps the backing track at 100% and sets vocals to 35%. Both tools use the [v1.2 B8 FP32 graphs](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/ec6bfd3a121a8869eebb41ed5497626d6cca96ad).

### Voice Clean excerpts

The opening 25 seconds retain the original demo audio. Each recording plays twice, first the input and then the same passage through **HarmoChrono Pro INT8 at 48 kHz**.

| Scene | Original WAV | Pro INT8 WAV | Listen for |
|---|---|---|---|
| Baby crying · DNS 2020 | [0:00](../samples/03_baby_crying/raw.wav?raw=true) | [0:05](../samples/03_baby_crying/harmochrono_pro_int8.wav?raw=true) | Listen for the crying after the adult finishes speaking. |
| Breathing near the mic · DNS 2020 | [0:10](../samples/02_mic_breathing/raw.wav?raw=true) | [0:13.5](../samples/02_mic_breathing/harmochrono_pro_int8.wav?raw=true) | Listen for the burst of breath after the words. |
| Headset noise · DNS5 | [0:17](../samples/05_headset_48k/raw.wav?raw=true) | [0:21](../samples/05_headset_48k/harmochrono_pro_int8.wav?raw=true) | Listen for steady background noise before and during speech. |

The times mark the start of each passage in the video. The links open the full WAV files. The selected excerpts cover 3.55–8.40 s of Baby Crying, 1.65–4.95 s of Mic Breathing and 0.85–4.65 s of Headset 48k. These three pairs use the same gain and 5 ms edge fades. No music plays over the voice comparisons.

## Hugging Face samples

The interactive player uses the eight original voice isolation WAVs from the [HarmoChrono WebGPU Space](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU). Each 22-second video below plays the complete original followed by Pro INT8.

| # | Sample | Original | Base INT8 | Pro INT8 | Video |
|---|---|---|---|---|---|
| 1 | Door Noise | [WAV](../samples/01_door_room/raw.wav?raw=true) | [FLAC](audio/01_door_room-base.flac?raw=true) | [WAV](../samples/01_door_room/harmochrono_pro_int8.wav?raw=true) | — |
| 2 | Mic Breathing | [WAV](../samples/02_mic_breathing/raw.wav?raw=true) | [FLAC](audio/02_mic_breathing-base.flac?raw=true) | [WAV](../samples/02_mic_breathing/harmochrono_pro_int8.wav?raw=true) | — |
| 3 | Baby Crying | [WAV](../samples/03_baby_crying/raw.wav?raw=true) | [FLAC](audio/03_baby_crying-base.flac?raw=true) | [WAV](../samples/03_baby_crying/harmochrono_pro_int8.wav?raw=true) | [Watch](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@main/media-kit/videos/03_baby_crying.mp4) |
| 4 | Dog Barking | [WAV](../samples/04_dog_barking/raw.wav?raw=true) | [FLAC](audio/04_dog_barking-base.flac?raw=true) | [WAV](../samples/04_dog_barking/harmochrono_pro_int8.wav?raw=true) | — |
| 5 | Headset 48k | [WAV](../samples/05_headset_48k/raw.wav?raw=true) | [FLAC](audio/05_headset_48k-base.flac?raw=true) | [WAV](../samples/05_headset_48k/harmochrono_pro_int8.wav?raw=true) | — |
| 6 | Speakerphone 48k | [WAV](../samples/06_speakerphone_48k/raw.wav?raw=true) | [FLAC](audio/06_speakerphone_48k-base.flac?raw=true) | [WAV](../samples/06_speakerphone_48k/harmochrono_pro_int8.wav?raw=true) | [Watch](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@main/media-kit/videos/06_speakerphone_48k.mp4) |
| 7 | 3-Talker Babble | [WAV](../samples/07_babble_3talker/raw.wav?raw=true) | [FLAC](audio/07_babble_3talker-base.flac?raw=true) | [WAV](../samples/07_babble_3talker/harmochrono_pro_int8.wav?raw=true) | — |
| 8 | Extreme Siren | [WAV](../samples/08_extreme_siren_babble/raw.wav?raw=true) | [FLAC](audio/08_extreme_siren_babble-base.flac?raw=true) | [WAV](../samples/08_extreme_siren_babble/harmochrono_pro_int8.wav?raw=true) | [Watch](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@main/media-kit/videos/08_extreme_siren_babble.mp4) |

## Interactive player

The [player](web/index.html) uses precomputed audio. Run the following command from the repository root, then open [the listening page](http://127.0.0.1:8793/media-kit/web/). No model download or build step is required.

```bash
python3 -m http.server 8793 --bind 127.0.0.1
```

Press **Play** and switch **Off / On** to hear the same moment in the recording. Choose HarmoChrono Pro or Base from the player. The waveform is seekable and looping starts enabled. The browser preserves the original timing and volume differences.

## Architecture

With the [local player](#interactive-player) running, open [Inside HarmoChrono](http://127.0.0.1:8793/media-kit/web/#architecture). Choose **Base** or **Pro**, select a sample rate and explore the five processing stages. The diagram controls change the illustration only. Audio comparisons use the same 48 kHz recordings.

The [16-second animation](architecture.gif?raw=true) shows Pro at 48 kHz. The waveforms illustrate the signal path. The [implementation notes](../docs/STREAMING.md) explain the frame sizes and delays.

## Sources and assets

The [eight original presets](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU/tree/4704ac3f9752cdaf0fcdb50822afac338c0fa9be/presets) match the raw WAVs in [samples](../samples/). The Pro WAVs come from the [model repository](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/samples). The additional lossless FLACs are Base INT8 v1.1.0 renders of the same inputs. The player uses 48 kHz precomputed outputs. Results from live inference can vary with the selected model and precision.

See the [sample manifest](../samples/manifest.json), [model and dataset notices](../WEIGHTS_LICENSE.md) and [Manrope font license](web/fonts/OFL.txt).

[Download the cover art](preview.png?raw=true)

## Logo files

![HarmoChrono logo on light and dark backgrounds](brand/preview.png)

[Vector icon](web/mark.svg) · [1024 px PNG](brand/mark-1024.png) · [Logo for light backgrounds](brand/harmochrono-on-light.png) · [Logo for dark backgrounds](brand/harmochrono-on-dark.png)

The curved crossbar of the H represents a sound wave. The lilac dot marks a beat. Use the square icon for avatars and the full name on slides or banners.

## About HarmoChrono

HarmoChrono Studio cleans speech, isolates a chosen speaker and separates vocals from stereo music. It runs locally with ONNX Runtime and supports 16 kHz and 48 kHz audio in 10 ms steps. A quiet participant can still be mistaken for a background speaker.

**Video** · 1 min 08 s · 1920 × 1080 · 30 fps · H.264 with 48 kHz stereo AAC

[Project README](../README.md) · [All eight sample sets](../samples/) · [Model weights](https://huggingface.co/VoVanPhuc/HarmoChrono) · [Streaming guide](../docs/STREAMING.md)
