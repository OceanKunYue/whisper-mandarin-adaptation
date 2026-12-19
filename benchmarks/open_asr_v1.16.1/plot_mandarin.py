import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt

target=Path(sys.argv[1])
with (target / 'mandarin_comparison.csv').open() as source:
 rows = [(r['model'], float(r['fleurs_cer_pct']), float(r['aishell1_cer_pct']),
          float(r['mean_cer_pct']), r['source']) for r in csv.DictReader(source)]
selected={
 'openai/whisper-large-v3-turbo':'Whisper large-v3-turbo',
 'openai/whisper-large-v3':'Whisper large-v3',
 'Qwen/Qwen3-ASR-1.7B-hf':'Qwen3-ASR 1.7B',
 'Qwen/Qwen3-ASR-0.6B-hf':'Qwen3-ASR 0.6B',
 'Whisper Turbo + Full':'Whisper Turbo + Full',
}
fig,ax=plt.subplots(1,3,figsize=(9.4,3),sharey=True)
subset=[r for r in rows if r[0] in selected]
for i,(a,title) in enumerate(zip(ax,['FLEURS Mandarin','AISHELL-1','Two-test mean'])):
 for j,row in enumerate(subset):
  a.barh(j,row[i+1],color='#13726e' if row[0]=='Whisper Turbo + Full' else '#9aa8b5',height=.57)
  a.text(row[i+1]+.10,j,f'{row[i+1]:.2f}',va='center',fontsize=9)
 a.set(title=title,xlim=(0,7.2),xlabel='CER (%)',yticks=range(len(subset)),yticklabels=[selected[r[0]] for r in subset])
 a.spines[['top','right','left']].set_visible(False)
 a.grid(axis='x',alpha=.2)
ax[0].invert_yaxis()
fig.tight_layout()
for suffix in ('pdf','png'):
 fig.savefig(target/f'mandarin_cer.{suffix}',dpi=300,bbox_inches='tight')
