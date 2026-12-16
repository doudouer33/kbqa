"""Offline, frozen BGE-M3 CLS vectors in Reader question order."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model', type=Path)
    p.add_argument('questions', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    questions = [json.loads(line) for line in args.questions.read_text().splitlines()]
    if len(questions) != 1000 or any(q['split'] != ('dev' if q['dataset']=='frames' else 'train')
                                     for q in questions):
        raise ValueError('Unexpected pilot pool')
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).cpu().eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(questions), 16):
            batch = tok([q['question'] for q in questions[start:start+16]],
                        padding=True, return_tensors='pt')
            cls = model(**batch).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(cls).numpy())
            if start % 160 == 0:
                print(start, flush=True)
    files = {f.name: sha(f) for f in args.model.iterdir()
             if f.suffix in ('.json', '.bin', '.model')}
    with args.output.open('xb') as f:
        np.savez(f, x=np.concatenate(vectors), questions=sha(args.questions),
                 files=json.dumps(files), torch=str(torch.__version__),
                 transformers=transformers.__version__)


if __name__ == '__main__':
    main()
