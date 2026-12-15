# HarmoChrono Studio — Chrome Web Store Submission Sheet

> Ready-to-paste copy and checklist for the Chrome Web Store Developer Dashboard (**Package:** `dist/harmochrono-studio-v1.1.0.zip`).
>
> **Important pre-submit check:** Push the latest `chrome_extension/PRIVACY.md` to GitHub `main` **before** clicking *Submit for review*, so the public Privacy Policy URL matches the narrowed `host_permissions` in `manifest.json`.

---

## 1. Upload Package

- **ZIP file:** `chrome_extension/dist/harmochrono-studio-v1.1.0.zip` (`~5.10 MB`, Manifest V3, all `onnxruntime-web` JS/WASM/Worker files bundled locally)

---

## 2. Store Listing Tab

### Title *(auto-filled from `manifest.json`)*
```text
HarmoChrono Studio
```

### Summary *(113 / 132 chars — auto-filled from `manifest.json`)*
```text
Real-time local audio enhancement and stereo music separation for your browser. 100% on-device via WebGPU & WASM.
```

### Detailed Description
```text
HarmoChrono Studio brings studio-grade, real-time neural audio processing directly into Chrome's Side Panel — running 100% locally on your device via bundled WebGPU and WebAssembly. No cloud servers, no accounts, and zero bytes of audio ever uploaded.

KEY FEATURES

• Voice Clean (48 kHz Pro & 16 kHz Base)
  Suppress background chatter, traffic, fans, barking, and room reverb in real time while keeping speech clear on lectures, podcasts, interviews, and calls. Includes a live Clean Strength blend control, instant Hold-to-Compare bypass, and a volatile 5-second A/B replay buffer.

• Music Splitter (48 kHz Live Stereo)
  Separate stereo vocals from instruments as you listen using an exact complement mixer. Switch instantly between Karaoke, Vocals (Acapella), Dialogue Boost, and Original presets, or fine-tune Vocals and Music levels (0%–150%) with built-in peak limiting.

• Voice Lock (Target Speaker Extraction)
  Grab a 3-second voice sample from the current tab (or load a short local reference clip) to isolate one speaker (Keep mode), suppress an interruption (Mute mode), or clean all voices. Speaker embeddings are stored strictly in volatile RAM and wiped automatically when capture stops or with one click.

• Local Lab (Private File Processing)
  Drop your own local WAV, MP3, or FLAC audio files (up to 60 seconds) to clean speech or split vocals and karaoke, audition A/B interactively, and export processed WAV files directly on your machine.

• Built-in Device Optimizer & Live Diagnostics
  Automatically detects WebGPU, shader-f16, and WASM SIMD capabilities, recommends the fastest models for your hardware, and provides transparent per-hop latency, RTF, underrun, and limiter readouts.

PRIVACY & COPYRIGHT COMMITMENT

• 100% On-Device Processing: All neural inference executes inside your browser using bundled onnxruntime-web WASM/WebGPU binaries. Zero audio, voiceprints, analytics, or telemetry ever leave your device.
• Live Playback Only for Tabs: Tab capture is used solely to enhance or mix live audio while you listen. HarmoChrono Studio does not record, rip, or export audio from captured browser tabs or streaming websites. WAV export works exclusively on local files you provide in Local Lab.
• Verified Model Downloads: Optional .onnx neural network weights are downloaded on demand only when you click Load/Activate, pinned to an immutable repository revision, verified via SHA-256 checksums, and cached locally in IndexedDB with 1-click deletion.
```

### Category & Language
- **Category:** `Tools`
- **Language:** `English`

### Graphic Assets *(all verified 24-bit RGB PNG, zero alpha)*
| Asset Slot | Required Size | Local File |
|---|---|---|
| Store Icon | `128×128` | `chrome_extension/assets/icons/icon128.png` |
| Screenshot 1 (Voice Clean) | `1280×800` | `chrome_extension/store_assets/01_voice_clean_1280x800.png` |
| Screenshot 2 (Music Splitter) | `1280×800` | `chrome_extension/store_assets/02_music_splitter_1280x800.png` |
| Screenshot 3 (Voice Lock) | `1280×800` | `chrome_extension/store_assets/03_voice_lock_1280x800.png` |
| Screenshot 4 (Local Lab) | `1280×800` | `chrome_extension/store_assets/04_local_files_1280x800.png` |
| Small Promo Tile | `440×280` | `chrome_extension/store_assets/promo_tile_440x280.png` |
| Marquee Promo Tile | `1400×560` | `chrome_extension/store_assets/marquee_1400x560.png` |

### Additional Fields
- **Homepage URL:** `https://github.com/vovanphuc/HarmoChrono`
- **Support URL:** `https://github.com/vovanphuc/HarmoChrono/issues`

---

## 3. Privacy Practices Tab

### Single Purpose Description
```text
Real-time, 100% on-device audio enhancement, vocal/music separation, and target speaker isolation for the user's active browser tab and local audio files.
```

### Permission Justifications

#### `sidePanel`
```text
Displays the HarmoChrono Studio audio control console (Voice Clean, Music Splitter, Voice Lock, Local Lab, live waveform meters, and settings) alongside the user's active tab without injecting UI overlays into web pages.
```

#### `tabCapture`
```text
Captures the live audio stream of the user's active tab strictly after an explicit user click on "Capture current tab" so the extension can run real-time on-device speech denoising, stereo vocal/music separation, or target speaker isolation and play the processed audio back to the user. Captured tab audio is never recorded, saved, exported, or uploaded.
```

#### `activeTab`
```text
Grants temporary access to identify and capture audio only from the currently active tab explicitly chosen by the user when invoking the extension, and to automatically stop capture and wipe volatile RAM buffers when that tab closes or navigates.
```

#### `offscreen`
```text
Creates a single offscreen document (with reasons USER_MEDIA and AUDIO_PLAYBACK) to host the Web Audio API AudioWorklet pipeline and dedicated WebGPU/WASM inference Web Worker so processed tab audio continues playing cleanly even if the user closes or collapses the Side Panel.
```

#### `storage`
```text
Stores lightweight non-personal UI preferences in chrome.storage.local (such as whether the first-run device recommendation card was dismissed) and ephemeral session state in chrome.storage.session (the active captured tab ID for clean lifecycle teardown if the Service Worker suspends). No audio, browsing history, or personal data is stored.
```

#### Host Permissions (`https://huggingface.co/VoVanPhuc/HarmoChrono/*`, `https://*.hf.co/*`)
```text
Used exclusively when the user explicitly clicks to download version-pinned, static .onnx neural network weight files from the official VoVanPhuc/HarmoChrono Hugging Face repository (which issues 302 redirects to *.hf.co LFS/Xet CDN hosts). Every downloaded weight file is verified against a hardcoded SHA-256 digest before being cached in local IndexedDB. No user data, cookies, or audio are transmitted in these requests, and no content scripts are injected into any host.
```

### Remote Code
- **Are you using remote code?** Select: **`No, I am not using Remote code`**
- *(If a justification box appears)*:
```text
All executable JavaScript, Web Worker, AudioWorklet, and WebAssembly binaries (including onnxruntime-web) are bundled directly inside the extension ZIP under vendor/ort/. External fetches to Hugging Face retrieve strictly static binary tensor weights (.onnx) verified by hardcoded SHA-256 hashes — never executable scripts or WebAssembly code.
```

### Data Usage Disclosures
- **Do you collect or transmit any of the following user data?** Leave **ALL** checkboxes **UNCHECKED** (zero data collected or transmitted).
- **Certifications:** Check **ALL 3** certification statements (data is not sold to third parties; not used/transferred for purposes unrelated to the single purpose; not used for creditworthiness or lending).

### Privacy Policy URL
```text
https://github.com/vovanphuc/HarmoChrono/blob/main/chrome_extension/PRIVACY.md
```

---

## 4. Reviewer Testing Instructions *(Paste into "Instructions for testing" if shown on the Package / Distribution tab)*

```text
No login, account, or API key is required. All processing runs 100% locally in Chrome.

1. Open any browser tab playing speech or music (for example, an HTML5 audio/video player or podcast page).
2. Click the HarmoChrono Studio toolbar icon to open the Chrome Side Panel.
3. Click "Capture current tab" and then click "Load / Activate Model" under Voice Clean (or Music Splitter). The extension downloads the SHA-256-verified .onnx weights directly from Hugging Face into local IndexedDB and processes the live tab audio locally with real-time IN/OUT waveforms, Clean Strength / Vocals & Music sliders, Hold-to-Compare bypass, and a 5-second volatile replay buffer.
4. Click "Stop capture" to restore normal tab audio playback and wipe all volatile RAM buffers.
5. (Optional) Open the "Files" (Local Lab) tab, drop any local .wav/.mp3 clip (<=60s), click "Process file", compare Original vs. Processed, and test local WAV export. Note that WAV export is strictly scoped to user-provided local files; live tab audio cannot be recorded or exported.
```
