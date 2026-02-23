# TTS Sandbox

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comparison sandbox for four voice-cloning TTS models: **OpenVoice v2**, **XTTS-v2**, **Chatterbox TTS**, and **Qwen3 TTS**. Each model runs in its own isolated virtual environment to avoid dependency conflicts, with automatic setup on first use.

## Models

| | OpenVoice v2 | XTTS-v2 | Chatterbox TTS | Qwen3 TTS |
|---|---|---|---|---|
| **Developer** | MyShell AI | Coqui AI | Resemble AI | Alibaba/Qwen |
| **Languages** | English + tone cloning across languages | 17 languages | English (multilingual beta) | 10 languages |
| **CUDA** | 12.1 | 12.1 | 12.4 | 12.4 |
| **Key params** | `tau` (clone strength), `speed` | `temperature`, `top_k`, `top_p` | `exaggeration`, `cfg_weight` | `language`, `ref_text` |
| **Repo** | [myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice) | [coqui-ai/TTS](https://github.com/coqui-ai/TTS) | [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) |

## Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support
- ~6 GB disk space for all three model environments

## Quick Start

No manual installation needed — dependencies install automatically on first run (~5-10 min per model).

```bash
# Test OpenVoice v2
python main.py --input audio.wav --model openvoice --config configs/openvoice.json

# Test XTTS-v2
python main.py --input audio.wav --model xtts --config configs/xtts.json

# Test Chatterbox TTS
python main.py --input audio.wav --model chatterbox --config configs/chatterbox.json

# Test Qwen3 TTS
python main.py --input audio.wav --model qwen3 --config configs/qwen3.json
```

### Command Options

| Flag | Description |
|------|-------------|
| `--input` | Reference audio file for voice cloning (required) |
| `--model` | `openvoice`, `xtts`, `chatterbox`, or `qwen3` (required) |
| `--config` | Configuration JSON file (required) |
| `--output` | Output audio path (optional, auto-generated if omitted) |
| `--reinstall` | Force reinstall dependencies |

## Configuration

Each model has its own config file in `configs/` with model-specific parameters. See `configs/openvoice.json` for an example with parameter descriptions in the `_comments` field.

## Contributing

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/my-change`)
3. Commit your changes
4. Open a pull request

## License

[MIT](LICENSE)
