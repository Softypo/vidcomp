# Third-party components

vidcomp does not ship these components. The installer downloads them from their official sources (PyPI, the
PyTorch and NVIDIA package indexes, Hugging Face and GitHub), and each keeps its own license.

## Models

| Model | Source | License |
|---|---|---|
| DITTO talking-head (code and weights) | [antgroup/ditto-talkinghead](https://github.com/antgroup/ditto-talkinghead), [digital-avatar/ditto-talkinghead](https://huggingface.co/digital-avatar/ditto-talkinghead) | Apache-2.0. The default avatar image comes from its examples |
| Whisper large-v3-turbo (CTranslate2 conversion) | [mobiuslabsgmbh/faster-whisper-large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) | MIT |
| Kokoro-82M | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Apache-2.0 |
| OmniVoice (optional) | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | Code Apache-2.0; **model weights CC BY-NC 4.0 (non-commercial use only)** |
| SoulX-FlashHead Lite (optional) | [Soul-AILab/SoulX-FlashHead](https://github.com/Soul-AILab/SoulX-FlashHead), [Soul-AILab/SoulX-FlashHead-1_3B](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B) | Code and transformer weights Apache-2.0; its video VAE (from LTX-Video 0.9) is **Open-RAIL-M** (use restrictions apply) |
| Anime face detection model face_detect_v1.4_s (finds the face in avatar pictures, also anime and drawings) | [deepghs/anime_face_detection](https://huggingface.co/deepghs/anime_face_detection) | MIT |
| LTX-Video 2B 0.9.8 distilled (optional, AI body movement) | [Lightricks/LTX-Video](https://huggingface.co/Lightricks/LTX-Video) | **LTXV Open Weights License 0.X**: free to use, including commercially, for people and entities with less than US$10M annual revenue; larger entities need a commercial license from Lightricks. Its use restrictions (Attachment A) apply to the model and to everything made with it. Full text in `engines/motion/LTX-Video-Open-Weights-License-0.X.txt`. vidcomp ships the model's two config files and three motion descriptions encoded with its T5 text encoder (`engines/motion/prompts.safetensors`, derived from [google/t5-v1_1-xxl](https://huggingface.co/google/t5-v1_1-xxl), Apache-2.0) |
| Real-ESRGAN compact model realesr-general-x4v3 (with FlashHead, optional upscaling) | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause |
| wav2vec2-base-960h (with FlashHead) | [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) | Apache-2.0 |

## Main libraries

| Library | License |
|---|---|
| PyTorch, torchvision, torchaudio | BSD-3-Clause |
| NVIDIA CUDA runtime libraries (bundled in PyTorch wheels) | NVIDIA EULA |
| NVIDIA TensorRT (tensorrt-cu12-libs) | NVIDIA TensorRT license (proprietary, free to use) |
| ONNX Runtime GPU | MIT |
| faster-whisper, CTranslate2 | MIT |
| kokoro, misaki | Apache-2.0 |
| omnivoice, transformers, diffusers, accelerate | Apache-2.0 |
| triton-windows (with FlashHead) | MIT |
| MediaPipe | Apache-2.0 |
| edge-tts | LGPL-3.0 / MIT |
| ddgs | MIT |
| FastAPI, Uvicorn, httpx | MIT / BSD-3-Clause |
| librosa | ISC |
| imageio-ffmpeg (includes an ffmpeg build) | BSD-2-Clause (ffmpeg: LGPL/GPL) |
| Pillow | MIT-CMU |
| truststore | MIT |
| uv | MIT / Apache-2.0 |

## Cloud services

The cloud voice and model services (Azure AI Speech, Microsoft Edge read-aloud, OpenAI, ElevenLabs, Fish Audio,
Cartesia, MiniMax and others) are subject to their providers' terms. Microsoft Edge read-aloud is an
unofficial interface, and its availability is not guaranteed.
