import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('scores', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
models = ['Turbo', 'Full', 'Whisper large-v3', 'Qwen3-ASR-0.6B',
          'Qwen3-ASR-1.7B', 'SenseVoiceSmall', 'FireRedASR2-LLM']
with a.scores.open() as source:
    rows = list(csv.DictReader(source))
scores = {(r['dataset'], r['model']): float(r['cer_pct']) for r in rows}
assert len(scores) == len(rows) == 14
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
for axis, split, title in zip(axes, ('aishell1', 'meeting'),
                              ('AISHELL-1', 'WenetSpeech Meeting'), strict=True):
    values = [scores[split, model] for model in models]
    axis.barh(models, values, color=['#147d77' if x == 'Full' else '#9baab5' for x in models])
    axis.set(xlabel='CER (%)', title=title, xlim=(0, max(values) * 1.2))
    for i, value in enumerate(values):
        axis.text(value + max(values)*.02, i, f'{value:.2f}', va='center')
    axis.spines[['top', 'right', 'left']].set_visible(False)
    axis.grid(axis='x', alpha=.2)
axes[0].invert_yaxis()
fig.tight_layout()
for suffix in ('pdf', 'png'):
    fig.savefig(a.output.with_suffix('.'+suffix), dpi=300)
