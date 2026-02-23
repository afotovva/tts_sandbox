"""
Qwen3 TTS implementation for multilingual voice cloning.
Supports 10 languages with voice cloning from as little as 3 seconds of reference audio.
"""
import os
import torch
from pathlib import Path


class Qwen3Model:
    """Qwen3 TTS model wrapper for multilingual voice cloning."""

    def __init__(self, config):
        """
        Initialize Qwen3 model with configuration.

        Args:
            config (dict): Configuration parameters for Qwen3

        Raises:
            RuntimeError: If CUDA is not available
        """
        self.config = config

        # Check for CUDA availability - REQUIRED for Qwen3 TTS
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available on this machine!\n\n"
                "Qwen3 TTS requires a CUDA-enabled GPU to run.\n\n"
                "Possible solutions:\n"
                "1. Install CUDA toolkit from NVIDIA: https://developer.nvidia.com/cuda-downloads\n"
                "2. Make sure you have a CUDA-capable NVIDIA GPU\n"
                "3. Check that your GPU drivers are up to date\n\n"
                "To check CUDA availability, run:\n"
                "  python -c \"import torch; print(f'CUDA available: {torch.cuda.is_available()}')\"\n"
            )

        self.device = 'cuda'
        print(f"Using device: {self.device}")
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        self.model = None

    def load_model(self):
        """Load Qwen3 TTS model."""
        try:
            from qwen_tts import Qwen3TTSModel
            print("Loading Qwen3 TTS model...")
            self.model = Qwen3TTSModel.from_pretrained()
            print(f"Qwen3 TTS loaded successfully on {self.device}")

        except ImportError as e:
            raise ImportError(
                f"Required packages not installed: {str(e)}\n"
                "Install with:\n"
                "  pip install qwen-tts\n"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load Qwen3 TTS model: {str(e)}")

    def synthesize(self, input_audio, output_path, text=None):
        """
        Synthesize audio with voice cloning using Qwen3 TTS.

        Args:
            input_audio (str): Path to reference audio file for voice cloning
            output_path (str): Path to save output audio
            text (str, optional): Text to synthesize. If None, raises error.

        Returns:
            str: Path to output audio file
        """
        if self.model is None:
            self.load_model()

        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # Text is required for Qwen3 TTS
        if text is None:
            raise ValueError(
                "Text must be provided for Qwen3 TTS. "
                "Provide translated text in config via 'translated_text'."
            )

        print("Generating audio with Qwen3 TTS...")

        # Get configuration parameters
        language = self.config.get('language', 'Auto')
        ref_text = self.config.get('ref_text', None)

        # Generate audio with voice cloning
        print(f"Synthesizing with parameters: language={language}, ref_text={'provided' if ref_text else 'None'}")
        wav = self.model.generate_voice_clone(
            text,
            language=language,
            ref_audio=input_audio,
            ref_text=ref_text
        )

        # Save the generated audio
        print(f"Saving audio to: {output_path}")

        import torchaudio as ta

        output_path = os.path.abspath(output_path)
        print(f"Writing to absolute path: {output_path}")

        ta.save(output_path, wav, self.model.sr)

        print(f"Audio saved to: {output_path}")
        return output_path


def process_audio(input_path, output_path, config):
    """
    Process audio file with Qwen3 TTS.

    Args:
        input_path (str): Path to input audio file (reference for voice cloning)
        output_path (str): Path to save output audio
        config (dict): Configuration parameters

    Returns:
        str: Path to output audio file
    """
    model = Qwen3Model(config)

    # Get translated text if provided in config
    text = config.get('translated_text', None)

    return model.synthesize(input_path, output_path, text=text)


if __name__ == '__main__':
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description='Qwen3 TTS processor')
    parser.add_argument('--input', type=str, required=True, help='Input audio file (reference)')
    parser.add_argument('--output', type=str, required=True, help='Output audio file')
    parser.add_argument('--config', type=str, required=True, help='Config JSON file')

    args = parser.parse_args()

    try:
        # Load config
        with open(args.config, 'r', encoding='utf-8') as f:
            config = json.load(f)

        # Process audio
        result = process_audio(args.input, args.output, config)

        print(f"SUCCESS: {result}")
        sys.exit(0)

    except Exception as e:
        print(f"ERROR: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
