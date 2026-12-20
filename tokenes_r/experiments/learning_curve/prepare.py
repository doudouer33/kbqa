"""Train-only expansion, deterministic exclusions and journaled G1 searches."""
import json
import os
import random
import unicodedata
from pathlib import Path
from importlib.metadata import version
from ..g2.train import sha, key, rows, check
from ... import g1_samples
from ...evaluate import normalize_answer, validate_gold
from ...g1_samples import dpr_questions, musique_questions, sample_train
from ...g1_retrieval import search_hits
from ...storage import config_id, open_run, export_json
from ...ops.wiki_tfds_build import check_index_files

CACHE = Path('tokenes_r/cache')
WORK = CACHE/'learning_curve-2000'
OLD = CACHE/'formal-v6-g0-g2-001/questions.jsonl'


def norm(q):
    return ' '.join(unicodedata.normalize('NFKC', q['question']).casefold().split()).rstrip(' ?!.')


def sample():
    old = list(rows(OLD))
    seen = set(map(norm, old))
    blocked = set(map(key, old))
    sources = json.loads(Path('tokenes_r/g1_samples_v1.json').read_text())['sources']
    groups, info = [], {}
    for d in ('nq', 'triviaqa', 'hotpotqa', 'musique'):
        source = sources[d]
        path = Path(source['path'])
        n = source['source_count']
        check(source['split']=='train' and sha(path)==source['sha256'], d)
        # Read the whole validated population through the unchanged frozen loader.
        from unittest.mock import patch
        with patch.object(g1_samples, 'COUNT', n):
            if d=='hotpotqa':
                pool = sample_train(path, n)[1]
            elif d=='musique':
                pool = musique_questions(path)
            else:
                pool = dpr_questions(path, d, n)
        check(len(set(map(key, pool)))==len(pool)==n, 'source IDs')
        unique = {}
        for q in sorted(pool, key=lambda q: int(q['qid']) if d in ('nq','triviaqa') else q['qid']):
            if key(q) not in blocked and norm(q) not in seen:
                unique.setdefault(norm(q), q)
        rng = random.Random(42)
        selected = rng.sample(list(unique.values()), 250)
        rejected = [q for q in selected if not all(map(normalize_answer, q['answers']))]
        if rejected:
            used = set(map(key, selected))
            reserve = [q for q in unique.values() if key(q) not in used and all(map(normalize_answer,q['answers']))]
            for q, replacement in zip(rejected, rng.sample(reserve,len(rejected))):
                selected[selected.index(q)] = replacement
        validate_gold(selected)
        seen.update(map(norm, selected))
        groups.append(selected)
        info[d] = dict(source, invalid_gold_replaced=[q['qid'] for q in rejected], eligible=len(unique), qids=[q['qid'] for q in selected])
        print(d, len(unique), flush=True)
    new = [q for block in zip(*groups) for q in block]
    check(len(set(map(key, old+new)))==2000 and len(seen)==len(set(map(norm,old)))+1000, 'overlap')
    export_json(WORK/'questions.jsonl', new, lines=True)
    export_json(WORK/'samples.json', dict(seed=42, sources=info, excluded_sha256=sha(OLD),
        algorithm='qid sorted (numeric DPR), exclude key and NFKC casefold text, first per text, random.sample',
        code=sha(Path(__file__)), questions_sha256=sha(WORK/'questions.jsonl')))


def retrieve():
    frozen = CACHE/'g1-tfds-20230601.en-001/bm25/manifest.json'
    cfg = json.loads(frozen.read_text())['config']
    index = Path(cfg['index_path']).parent
    check(version('pyserini')==cfg['pyserini'] and sha(index/'index.sha256')==cfg['index_manifest_sha256']
          and cfg['top_k']==64 and cfg['questions_sha256']==sha(OLD), 'G1')
    check_index_files(index)
    cfg.update(questions_sha256=sha(WORK/'questions.jsonl'), source_sha256=sha(Path(__file__)))
    out = WORK/'bm25'
    os.environ.update(OPENAI_API_KEY='local-bm25-placeholder', OPENAI_ORG_KEY='local-bm25-placeholder',
                      OPENAI_BASE_URL='http://127.0.0.1:9')
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher(cfg['index_path'])
    check(s.num_docs==cfg['index_documents'], 'index size')
    s.set_bm25(cfg['k1'], cfg['b'])
    manifest = dict(config=cfg, config_id=config_id(cfg))
    with open_run(out, manifest, out.exists()) as (j, m):
        export_json(out/'manifest.json', m)
        saved = j.latest('retrieval')
        for i,q in enumerate(rows(WORK/'questions.jsonl')):
            if key(q) not in saved:
                hits = search_hits(s, q['question'])
                check(all(h['id'].startswith('20230601.en:') for h in hits), 'snapshot')
                j.append('retrieval', key(q), dict(dataset=q['dataset'], split='train', qid=q['qid'],
                         status='ok', hits=hits, config_id=m['config_id']))
            if i%100==99:
                print(i+1, flush=True)
        saved = j.latest('retrieval')
        check(len(saved)==1000, 'retrieval')
        export_json(out/'retrieval.jsonl', saved.values(), lines=True)
    s.close()


if __name__=='__main__':
    if not (WORK/'samples.json').exists():
        sample()
    check(sha(WORK/'questions.jsonl')==json.loads((WORK/'samples.json').read_text())['questions_sha256'], 'sample')
    retrieve()
