# Recovered experiment artifacts

| Asset | Recovery and sharing status |
| --- | --- |
| Original sample lists | Ten ordered selections from the local archive and recovered single-stage runs are provided in `selections/` as corpus and utterance ID only. Obtain audio and transcripts through the original providers. |
| Evaluated adapters | Eight progressive and ablation checkpoints were located, including both controls at update 800. `adapter_checksums.csv` provides SHA-256 fingerprints and sizes. Binary weights are each about 106 MiB and are omitted from this Git package. Four selected single-stage adapters were located on the experiment instance. Their fingerprints are in `single_stage_adapter_checksums.csv`. |
| Per-utterance predictions | The fixed-800 pair, A1-E, and the three paired A1-T/Full Meeting runs were recovered. `single_stage_meeting_edit_counts.csv` gives counts for all seven runs. `fixed800_utterance_edit_counts.csv` provides the aligned utterance IDs and sufficient counts for corpus CER. Reference and decoded text are omitted because they can reproduce source speech content. |
| Meeting ID mapping | `meeting_groups.csv` reconstructs the 197 groups from official WenetSpeech source names by recording date and the room/session code, omitting channel and clip suffixes. It uses anonymous group labels. Coverage was checked against all 8,370 evaluated utterances. |
| Bootstrap seed | The original meeting-cluster seed was not located. Seed 20260917 is documented for the earlier utterance-level significance analysis. It is not evidence of the meeting-level seed. |

The fixed-update artifact contains 8,370 utterances and 220,385 reference characters. Summing its edit counts reproduces 12.93% and 18.60% CER for Full and general-only continuation. Audio, transcripts, machine-specific paths, and training state are excluded.

With the reconstructed groups and example seed 42, the fixed-step 20,000-draw interval is approximately [−6.29, −5.08] pp. The manuscript reports [−6.28, −5.08] pp. The original random seed and draw order have not been verified.
