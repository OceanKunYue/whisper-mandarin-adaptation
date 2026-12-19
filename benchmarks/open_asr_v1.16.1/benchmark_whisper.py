import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

parser = argparse.ArgumentParser()
parser.add_argument('--base', required=True)
parser.add_argument('--adapter', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--batch', type=int, default=8)
parser.add_argument('manifests', nargs='+', type=Path)
args = parser.parse_args()

processor = WhisperProcessor.from_pretrained(args.base, local_files_only=True)
model = WhisperForConditionalGeneration.from_pretrained(
    args.base, torch_dtype=torch.float16, local_files_only=True
)
model = PeftModel.from_pretrained(model, args.adapter).cuda().eval()

@torch.inference_mode()
def transcribe(rows):
    audio = []
    for row in rows:
        samples, rate = sf.read(row['wav'], dtype='float32')
        if rate != 16000 or samples.ndim != 1:
            raise ValueError(f"Expected 16 kHz mono: {row['id']}")
        audio.append(samples)
    features = processor.feature_extractor(
        audio, sampling_rate=16000, return_tensors='pt'
    ).input_features
    torch.cuda.synchronize()
    start = time.perf_counter()
    tokens = model.generate(
        features.to('cuda', dtype=torch.float16),
        language='zh', task='transcribe', max_new_tokens=128, num_beams=1,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return processor.batch_decode(tokens, skip_special_tokens=True), sum(map(len, audio)) / 16000, elapsed

with open(args.output, 'x') as output:
    for manifest in args.manifests:
        with manifest.open() as source:
            rows = [json.loads(line) for line in source]
        assert rows and all(Path(row['wav']).is_file() for row in rows)
        transcribe(rows[:args.batch])
        total_audio = total_time = 0
        for i in range(0, len(rows), args.batch):
            batch = rows[i:i + args.batch]
            predictions, seconds, elapsed = transcribe(batch)
            total_audio += seconds
            total_time += elapsed
            for row, hyp in zip(batch, predictions, strict=True):
                print(json.dumps(dict(dataset=manifest.stem, id=row['id'], hyp=hyp), ensure_ascii=False), file=output, flush=True)
            if i % (args.batch * 20) == 0:
                print(manifest.stem, i + len(batch), '/', len(rows), 'RTFx', round(total_audio / total_time, 2), flush=True)
        print(json.dumps(dict(dataset=manifest.stem, n=len(rows), audio_seconds=total_audio, generation_seconds=total_time, rtfx=total_audio/total_time)), flush=True)
