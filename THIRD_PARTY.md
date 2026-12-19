# Third-party components

Resona builds on the following projects. Their licenses apply to their code and weights. Lock
files (`Cargo.lock`, `engine/uv.lock`, `app/package-lock.json`) list every transitive dependency.

## Models and algorithms

| Component | Used for | License |
|---|---|---|
| [RVC (Retrieval-based Voice Conversion WebUI)](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | Model format and synthesizer architecture (re-implemented in `engine/resona_engine/rvc`) | MIT |
| [ContentVec](https://github.com/auspicious3000/contentvec) (`lengyue233/content-vec-best` weights) | Speech features | MIT |
| RMVPE (`rmvpe.pt`, as distributed in the RVC project's model repository) | Pitch (F0) estimation | As released with RVC (MIT) |
| [torchfcpe](https://github.com/CNChTu/FCPE) | Alternative pitch estimator | MIT |
| [RNNoise](https://github.com/xiph/rnnoise) via [nnnoiseless](https://github.com/jneem/nnnoiseless) | Noise suppression and voice detection | BSD-3-Clause |
| Freeverb (Jezar at Dreampoint) | Reverb structure | Public domain |

Voice models (`.pth` / `.index`) belong to their authors and are never bundled with or committed to
this repository.

## Engine (Python)

| Package | License |
|---|---|
| PyTorch | BSD-3-Clause |
| Hugging Face Transformers | Apache-2.0 |
| faiss-cpu | MIT |
| NumPy | BSD-3-Clause |
| soundfile (libsndfile) | BSD-3-Clause (LGPL-2.1 library) |
| soxr (libsoxr) | LGPL-2.1 |

## Host and app (Rust)

| Crate | License |
|---|---|
| Tauri and its plugins | MIT or Apache-2.0 |
| wasapi | MIT |
| windows | MIT or Apache-2.0 |
| rtrb | MIT or Apache-2.0 |
| symphonia | MPL-2.0 |
| hound | Apache-2.0 |
| serde, serde_json, parking_lot, crossbeam-channel, thiserror, log | MIT or Apache-2.0 |
| zip | MIT |

## UI

| Package | License |
|---|---|
| Svelte | MIT |
| Vite | MIT |
| Phosphor Icons (`phosphor-svelte`) | MIT |
| Geist and Geist Mono fonts (`@fontsource-variable`) | SIL Open Font License 1.1 |

## Windows installer

The installer includes [uv 0.11.24](https://github.com/astral-sh/uv/tree/0.11.24) to install Python and engine dependencies.

MIT License

Copyright (c) 2025 Astral Software Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
