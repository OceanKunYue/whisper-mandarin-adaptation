# Recovered experiment artifacts

| Asset | Recovery and sharing status |
| --- | --- |
| Original sample lists | Ten ordered selections from the local archive and recovered single-stage runs are provided in `selections/` as corpus and utterance ID only. Obtain audio and transcripts through the original providers. |
| Evaluated adapters | Eight progressive and ablation checkpoints were located, including both controls at update 800. `adapter_checksums.csv` provides SHA-256 fingerprints and sizes. Binary weights are each about 106 MiB and are distributed through the checkpoint links in the root README. Four selected single-stage adapters were located on the experiment instance. Their fingerprints are in `single_stage_adapter_checksums.csv`. |
| Per-utterance predictions | The fixed-800 pair, A1-E, and the three paired A1-T/Full Meeting runs were recovered. `single_stage_meeting_edit_counts.csv` gives counts for all seven runs. `fixed800_utterance_edit_counts.csv` provides the aligned utterance IDs and sufficient counts for corpus CER. Reference and decoded text are omitted because they can reproduce source speech content. |
| Meeting ID mapping | `meeting_groups.csv` reconstructs the 197 groups from official WenetSpeech source names by recording date and the room/session code, omitting channel and clip suffixes. It uses anonymous group labels. Coverage was checked against all 8,370 evaluated utterances. |
| Bootstrap seed | The original meeting-cluster seed was not located. Seed 20260917 is documented for the earlier utterance-level significance analysis. It is not evidence of the meeting-level seed. |

The fixed-update artifact contains 8,370 utterances and 220,385 reference characters. Summing its edit counts reproduces 12.93% and 18.60% CER for Full and general-only continuation. Audio, transcripts, machine-specific paths, and training state are excluded.

With the reconstructed groups and example seed 42, the fixed-step 20,000-draw interval is approximately [−6.29, −5.08] pp. The manuscript reports [−6.28, −5.08] pp. The original random seed and draw order have not been verified.

## Deterministic recomputation of the three paper comparisons

Run from the repository root with NumPy available:

```bash
python -m reproduction.analysis.recompute_meeting_comparisons --seed 42 --replicates 20000 > /tmp/meeting_comparisons_recomputed.csv
diff -u results/meeting_comparisons_recomputed.csv /tmp/meeting_comparisons_recomputed.csv
```

The recorded run used NumPy 2.3.5, PCG64 seed 42, and 20,000 draws of 197 meetings with replacement. Meeting labels are sorted lexicographically before sampling. All comparisons and all fitted seed pairs use the same index draws. For each draw, CER differences use the sum of reference characters in the sampled meetings. The A1-T mean weights the three fitted pairs equally. The 95% interval uses the linear 2.5th and 97.5th percentiles.

The current manuscript values are in `results/meeting_comparisons.csv` and `results/table_06.csv`. The original manuscript values are archived under `results/historical/`. The new CSV preserves six decimal places. At manuscript precision:

| Comparison | Paper 95% CI (pp) | Recomputed 95% CI (pp) |
| --- | --- | --- |
| Fixed Stage 2 update 800 | [−6.28, −5.08] | [−6.29, −5.08] |
| A1-E minus Full | [+0.43, +1.28] | [+0.43, +1.28] |
| A1-T minus Full, mean | [−0.84, −0.03] | [−0.83, −0.03] |
| A1-T minus Full, seed 20260911 | [−1.01, −0.36] | [−1.00, −0.36] |
| A1-T minus Full, seed 20260921 | [−1.53, −0.25] | [−1.51, −0.26] |
| A1-T minus Full, seed 20260931 | [−0.30, +0.84] | [−0.30, +0.83] |

The original meeting-level seed and draw order could not be verified in the local archive or the inspected experiment instance. The archived seed 20260917 belongs to the earlier utterance-level analysis.
