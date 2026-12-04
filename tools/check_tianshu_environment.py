#!/usr/bin/env python3
"""Check immutable model/data inputs and competition dependencies without a GPU."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json

ROOT = Path(__file__).resolve().parents[1]

def check_files(root, spec):
    for row in json.loads(spec.read_text()):
        path = root / row['file']
        if not path.is_file() or path.stat().st_size != row['bytes']:
            raise RuntimeError(f'Input missing or unexpected size: {path}')
        with path.open('rb') as f:
            value = hashlib.file_digest(f, 'sha256').hexdigest()
        if value != row['sha256']:
            raise RuntimeError(f'Input SHA256 mismatch: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    expected = {'torch':'2.10.0+corex.4.5.0','vllm':'0.24.0+empty',
                'flagtree':'0.6.2a3+iluvatar3.6','numpy':'1.26.4',
                'transformers':'5.14.1','evalscope':'1.11.1'}
    for name, version in expected.items():
        actual = importlib.metadata.version(name)
        if actual != version:
            raise RuntimeError(f'{name}: expected {version}, found {actual}')
    check_files(args.model, ROOT/'vllm_fl/tianshu/model_files.json')
    check_files(args.dataset, ROOT/'vllm_fl/tianshu/dataset_files.json')
    rows = [json.loads(line) for line in (args.dataset/'test.jsonl').read_text().splitlines() if line.strip()]
    levels = [row for row in rows if str(row.get('level')) in ('3', 'Level 3')]
    if len(rows) != 500 or len(levels) != 105:
        raise RuntimeError(f'Unexpected Math dataset: {len(rows)} total, {len(levels)} Level 3')
    print('Model, tokenizer, dataset and dependency versions verified; 500 total / 105 Level 3.')

if __name__ == '__main__':
    main()
