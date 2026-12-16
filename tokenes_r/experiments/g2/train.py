"""Validate frozen inputs and write only new local OOF artifacts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from ...labels.budget import K, bootstrap, dars, group, robust, single
from ...routing.ordinal import folds, predict, retrieval


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def key(row):
    return row['dataset'], row['split'], row['qid']


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(cache, features):
    src = cache/'formal-v6-g0-g2-001'
    judge = cache/'v6-judge-14b-003'
    hits = cache/'g1-tfds-20230601.en-001/bm25/retrieval.jsonl'
    manifest = json.loads((judge/'manifest.json').read_text())
    check(manifest['config_id'] == '240c1996a1800804ebbac1daf7f4da3a49860da6860ee49d793069ba20ea05c9',
          'J1 manifest')
    config = manifest['config']
    files = {src/f: h for f, h in config['source_files'].items()}
    files[judge/'mapping.jsonl'] = config['prepared']['mapping.jsonl']
    files[hits] = '654a37979e93edf804e7b73ee52ddc2aa03e3f900f00b5ed9e9223e6b86c7185'
    files[judge/'judge_scores.jsonl'] = '062df89eaad566af274108e9a84b7854af4cb0d2e74a19d21d1a3fee9fcbbda7'
    for path, digest in files.items():
        check(sha(path) == digest, path)
    pool = list(map(key, rows(src/'questions.jsonl')))
    index = {q: i for i, q in enumerate(pool)}
    ds = np.array([d for d, _, _ in pool])
    check(len(index) == len(pool) == 1000 and sorted(Counter(ds).values()) == [200]*5
          and all(s == ('dev' if d == 'frames' else 'train') for d, s, _ in pool), 'pool')
    enc = np.load(features)
    x = enc['x'].astype(float)
    check(enc['questions'] == files[src/'questions.jsonl'] and x.shape == (1000, 1024)
          and np.allclose(np.linalg.norm(x, axis=1), 1), 'encoder')
    scores = {}
    for r in rows(hits):
        check(key(r) not in scores and r['status']=='ok' and
              [h['rank'] for h in r['hits']] == list(range(1, 65)), 'retrieval')
        scores[key(r)] = [h['score'] for h in r['hits']]
    check(scores.keys() == index.keys(), 'retrieval coverage')
    j1 = {}
    for r in rows(judge/'judge_scores.jsonl'):
        choice = r['response']['choices'][0]
        uid = r['judge_id']
        check(uid not in j1 and r['status']=='ok' and choice['finish_reason']=='stop'
              and choice['text'].strip() == ('TRUE' if r['semantic_acc'] else 'FALSE'), uid)
        j1[uid] = r['semantic_acc']
    y = np.zeros((3, 1000, 8, 8))
    pending = {(i, int(k), o) for i in range(1000)
               for k, n in zip(K, (1, 1, 2, 8, 8, 8, 8, 8)) for o in range(n)}
    used = set()
    for r in rows(judge/'mapping.jsonl'):
        i, k, o = index[key(r)], r['k'], r['order_id']
        pending.remove((i, k, o))
        uid = r['judge_id']
        if uid:
            used.add(uid)
        check(r['reader']=='14b' and ((uid and r['status']=='ok') or
              (not uid and r['status'] in ('format_error', 'truncated') and not r['string_acc'])), r)
        y[:, i, list(K).index(k), o] = j1[uid] if uid else 0, r['string_acc'], r['reader_tokens']
    check(not pending and used == j1.keys() and len(used) == 16019, 'coverage')
    meta = dict(inputs={str(p): h for p, h in files.items()}, encoder=json.loads(str(enc['files'])),
                torch=str(enc['torch']), transformers=str(enc['transformers']), features=sha(features),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    return pool, ds, x, retrieval(np.array([scores[q] for q in pool])), y, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cache', type=Path)
    p.add_argument('features', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    pool, ds, x, bm, data, meta = load(a.cache, a.features)
    a.out.mkdir()
    fold = folds(ds)
    (a.out/'manifest.json').write_text(json.dumps(meta, indent=2))
    tokens = data[2]
    for name, y in zip(('J1', 'String'), data):
        obs = group(y)
        hard, soft = robust(obs), bootstrap(obs)
        one = single(y)
        arrays = dict(keys=np.array(pool), dataset=ds, fold=fold, acc=y[:, :, 0],
                      tokens=tokens[:, :, 0], A=hard, B=robust(group(y, True)),
                      singleA=one, singleB=single(y, True), soft=soft)
        for method, (h, s) in dict(L1=(one, None), L6=(hard, soft),
                                    L5=dars(obs, tokens), retrieval=(hard, soft)).items():
            print(name, method, flush=True)
            arrays[method], arrays[method+'_p'] = predict(
                x, fold, h, s, bm if method=='retrieval' else None)
            arrays[method+'_hard'] = h
        np.savez(a.out/(name+'.npz'), **arrays)


if __name__ == '__main__':
    main()
