"""Paired corpus-CER percentile intervals clustered by meeting."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from reproduction.evaluation.asr_official_eval import edits, norm
from reproduction.analysis.paired_cer_significance import read_jsonl, reference_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', nargs=2, type=Path, action='append', required=True)
    parser.add_argument('--mapping', type=Path, required=True, help='CSV with id,meeting_id')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--replicates', type=int, default=20000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error('--replicates must be positive')
    mapping = {}
    with args.mapping.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            uid, group = row['id'], row['meeting_id']
            if not uid or not group or uid in mapping:
                raise ValueError('Empty or duplicate mapping ID')
            mapping[uid] = group
    groups = sorted(set(mapping.values()))
    index = {group: j for j, group in enumerate(groups)}
    lengths = np.zeros(len(groups), dtype=int)
    reference = None
    deltas = []
    for path_a, path_b in args.pair:
        a, b = read_jsonl(path_a), read_jsonl(path_b)
        if not a or a.keys() != b.keys() or a.keys() != mapping.keys():
            raise ValueError('Predictions and mapping must have identical nonempty ID sets')
        refs = {uid: norm(reference_text(row)) for uid, row in a.items()}
        if refs != {uid: norm(reference_text(row)) for uid, row in b.items()} or (
            reference is not None and refs != reference
        ):
            raise ValueError('Normalized references differ')
        delta = np.zeros(len(groups), dtype=int)
        for uid in sorted(a):
            j = index[mapping[uid]]
            ref = reference_text(a[uid])
            if reference is None:
                lengths[j] += len(refs[uid])
            delta[j] += edits(ref, str(a[uid]['hyp'])) - edits(ref, str(b[uid]['hyp']))
        reference = refs
        deltas.append(delta)
    if np.any(lengths == 0):
        raise ValueError('Every meeting must contribute reference characters')
    deltas = np.array(deltas)
    draws = np.random.default_rng(args.seed).integers(len(groups), size=(args.replicates, len(groups)))
    estimates = 100 * deltas[:, draws].sum(axis=-1) / lengths[draws].sum(axis=-1)
    point = 100 * deltas.sum(axis=1) / lengths.sum()
    def summary(value, samples):
        return {'delta_pp': float(value), 'ci95_pp': np.percentile(samples, [2.5, 97.5]).tolist()}
    print(json.dumps({'utterances': len(mapping), 'meetings': len(groups),
                      'reference_characters': int(lengths.sum()),
                      'pairs': [summary(value, row) for value, row in zip(point, estimates)],
                      'mean': summary(point.mean(), estimates.mean(axis=0))}, indent=2))


if __name__ == '__main__':
    main()
