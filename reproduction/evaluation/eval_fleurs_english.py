#!/usr/bin/env python3
"""Evaluate Whisper Turbo or a LoRA adapter on FLEURS en_us with English WER."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from whisper.normalizers import EnglishTextNormalizer

def edit(a,b):
    x=list(a.split()); y=list(b.split()); dp=list(range(len(y)+1))
    for i,u in enumerate(x,1):
        prev=dp[0]; dp[0]=i
        for j,v in enumerate(y,1):
            cur=dp[j]; dp[j]=prev if u==v else 1+min(prev,dp[j],dp[j-1]); prev=cur
    return dp[-1]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',required=True); ap.add_argument('--base',default='openai/whisper-large-v3-turbo'); ap.add_argument('--adapter',default=''); ap.add_argument('--out',required=True); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--device',default='auto'); ap.add_argument('--resume',action='store_true'); args=ap.parse_args()
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    rows=[json.loads(x) for x in Path(args.manifest).open(encoding='utf-8') if x.strip()]
    if args.limit: rows=rows[:args.limit]
    normal=EnglishTextNormalizer()
    # A PEFT adapter does not own the tokenizer/feature extractor. Always load
    # the processor from the base model so baseline and adapter use exactly the
    # same frontend and to avoid stale tokenizer_config.json files in adapters.
    proc=WhisperProcessor.from_pretrained(args.base, language='en', task='transcribe', local_files_only=Path(args.base).is_dir())
    model_dtype = torch.float16 if device.startswith('cuda') else torch.float32
    model=WhisperForConditionalGeneration.from_pretrained(args.base, torch_dtype=model_dtype, local_files_only=Path(args.base).is_dir())
    if args.adapter:
        from peft import PeftModel; model=PeftModel.from_pretrained(model,args.adapter)
    model.to(device); model.eval(); out=Path(args.out); results=[]; done=set()
    if args.resume and out.is_file():
        for line in out.open(encoding='utf-8'):
            try: rec=json.loads(line)
            except json.JSONDecodeError: break
            results.append(rec); done.add(str(rec.get('id') or ''))
    import whisper
    for i,r in enumerate(rows,1):
        if str(r.get('id') or '') in done: continue
        feat=proc.feature_extractor(whisper.load_audio(r['wav']), sampling_rate=16000, return_tensors='pt').input_features.to(device, dtype=next(model.parameters()).dtype)
        with torch.no_grad(): generated=model.generate(feat, language='en', task='transcribe', max_new_tokens=128)
        hyp=proc.batch_decode(generated, skip_special_tokens=True)[0].strip(); ref=normal(r['text_gold']); hn=normal(hyp); e=edit(ref,hn)
        results.append({**r,'hyp_raw':hyp,'ref_norm':ref,'hyp_norm':hn,'errors':e,'ref_words':len(ref.split()),'wer':e/max(1,len(ref.split()))})
        out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('a' if args.resume or out.exists() else 'w',encoding='utf-8') as f: f.write(json.dumps(results[-1],ensure_ascii=False)+'\n')
        print(f'[{i}/{len(rows)}] wer={results[-1]["wer"]:.3f} hyp={hyp[:60]!r}',flush=True)
    if not args.resume: out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results),encoding='utf-8')
    E=sum(r['errors'] for r in results); N=sum(r['ref_words'] for r in results); summary={'n':len(results),'corpus_wer':E/max(1,N),'exact':sum(r['ref_norm']==r['hyp_norm'] for r in results)/max(1,len(results)),'normalizer':'Whisper EnglishTextNormalizer','language':'en','task':'transcribe','base':args.base,'adapter':args.adapter or None,'device':device,'manifest':args.manifest,'out':str(out)}
    out.with_suffix('.summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
