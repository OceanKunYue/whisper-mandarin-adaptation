"""Score saved hypotheses against the pinned Mandarin test references."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
import regex
from rapidfuzz.distance import Levenshtein
from normalizer.chinese_normalizer import ChineseTextNormalizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('dataset', choices=('aishell1', 'fleurs'))
parser.add_argument('benchmark_parquet', type=Path)
parser.add_argument('predictions_jsonl', type=Path)
args = parser.parse_args()

pattern = r'BAC\d+S\d+W\d+' if args.dataset == 'aishell1' else r'\d{10,}'
references = pq.read_table(args.benchmark_parquet, columns=['file_name', 'text']).to_pylist()
with args.predictions_jsonl.open() as source:
    predictions = [json.loads(line) for line in source]
by_id = {row['id']: row for row in predictions}
ref_ids = [re.findall(pattern, row['file_name']) for row in references]
if any(len(ids) != 1 for ids in ref_ids):
    raise ValueError('Expected exactly one utterance ID per official test row.')
ids = [ids[0] for ids in ref_ids]
if len(by_id) != len(predictions) or len(ids) != len(set(ids)) or set(ids) != by_id.keys():
    raise ValueError('Official test IDs and prediction IDs must match one-to-one.')

normalizer = ChineseTextNormalizer()

def characters(text):
    return regex.findall(r'\X', ''.join(normalizer(text).split()))

reference_count = edit_count = normalized_matches = 0
for uid, row in zip(ids, references, strict=True):
    prediction = by_id[uid]
    gold = characters(row['text'])
    edit_count += Levenshtein.distance(gold, characters(prediction['hyp']))
    reference_count += len(gold)
    normalized_matches += int('text' in prediction and gold == characters(prediction['text']))
writer = csv.writer(sys.stdout)
writer.writerow(['dataset', 'matched_utterances', 'reference_chars', 'edits',
                 'cer_percent', 'normalized_reference_matches'])
writer.writerow([args.dataset, len(ids), reference_count, edit_count,
                 100 * edit_count / reference_count, normalized_matches])
