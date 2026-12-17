# Recovered experiment artifacts

| Asset | Recovery and sharing status |
| --- | --- |
| Original sample lists | Eight ordered selections from the local Stage 1 and Stage 2 archives are provided in `selections/` as corpus and utterance ID only. Obtain audio and transcripts through the original providers. A1-E and A1-T original selection files were not located. |
| Evaluated adapters | Eight progressive and ablation checkpoints were located, including both controls at update 800. `adapter_checksums.csv` provides SHA-256 fingerprints and sizes. Binary weights are each about 106 MiB and are omitted from this Git package. A1-E and A1-T adapters were not verified in the local archive. |
| Per-utterance predictions | The fixed-800 prediction pair was recovered. `fixed800_utterance_edit_counts.csv` provides the aligned utterance IDs and sufficient counts for corpus CER. Reference and decoded text are omitted because they can reproduce source speech content. |
| Meeting ID mapping | The exact 197-meeting mapping was not located in the local archive. The supplied edit counts do not assign clusters and cannot alone recreate the published meeting-cluster interval. |
| Bootstrap seed | The original meeting-cluster seed was not located. Seed 20260917 is documented for the earlier utterance-level significance analysis. It is not evidence of the meeting-level seed. |

The fixed-update artifact contains 8,370 utterances and 220,385 reference characters. Summing its edit counts reproduces 12.93% and 18.60% CER for Full and general-only continuation. Audio, transcripts, machine-specific paths, and training state are excluded.
