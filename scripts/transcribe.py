"""Transcribe a local recording with the Full Mandarin Whisper adapter."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

BASE = "openai/whisper-large-v3-turbo"
REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
SAMPLE_RATE = 16000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="UTF-8 transcript path (default: input stem + .txt)")
    parser.add_argument("--base", default=BASE, help="Fixed default base or a local model directory")
    args = parser.parse_args()
    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")
    if not all((args.adapter / name).is_file()
               for name in ("adapter_config.json", "adapter_model.safetensors")):
        parser.error(f"Adapter directory is incomplete: {args.adapter}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg and args.audio.suffix.lower() != ".wav":
        parser.error("Install FFmpeg and make it available on PATH.")
    output = args.output or args.audio.with_suffix(".txt")
    if output.resolve() == args.audio.resolve():
        parser.error("The transcript path must differ from the input audio path.")

    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    settings = {"revision": REVISION} if args.base == BASE else {"local_files_only": True}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(args.base, **settings)
    base = WhisperForConditionalGeneration.from_pretrained(args.base, torch_dtype=dtype, **settings)
    model = PeftModel.from_pretrained(base, str(args.adapter)).to(device).eval()

    segments = []
    with tempfile.TemporaryFile() as pcm:
        if ffmpeg:
            subprocess.run(
                [ffmpeg, "-nostdin", "-v", "error", "-i", str(args.audio.resolve()),
                 "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
                stdout=pcm, check=True,
            )
        else:
            import soundfile as sf

            with sf.SoundFile(args.audio) as wav:
                if wav.samplerate != SAMPLE_RATE:
                    parser.error("Install FFmpeg to resample WAV files to 16 kHz.")
                for block in wav.blocks(blocksize=30 * SAMPLE_RATE, dtype="float32", always_2d=True):
                    pcm.write(block.mean(axis=1).astype("<f4").tobytes())
        pcm.seek(0)
        with torch.inference_mode():
            while block := pcm.read(30 * SAMPLE_RATE * 4):
                audio = np.frombuffer(block, dtype="<f4").copy()
                inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                                   return_attention_mask=True)
                ids = model.generate(
                    inputs.input_features.to(device=device, dtype=dtype),
                    attention_mask=inputs.attention_mask.to(device),
                    language="zh", task="transcribe",
                )
                text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
                if text:
                    segments.append(text)
    transcript = "\n".join(segments)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(transcript + "\n" if transcript else "", encoding="utf-8")
    print(transcript)


if __name__ == "__main__":
    main()
