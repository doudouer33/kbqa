"""G2 A bank using the frozen serial V6 client, one durable attempt per response."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sqlite3
import time
import numpy as np
from ...adapters import load_tokenizer
from ...evaluate import RETRYABLE_GENERATION, validate_gold
from ...g1_retrieval import KS, reader_prefix
from ...ops.formal_original import PROMPT, V6Tokenizer, DEPLOYMENT_SHA
from ...ops.formal_perturbations import (order_bank, fields, settings_for, make_client,
    WindowEnded, READER_CONFIG, audit_prediction, prediction_key)
from ...ops.formal_reader import input_profile, read_json
from ...ops.prompt_compare import is_refusal
from ...storage import config_id, export_json, open_run
from .common import WORK, CACHE, OLD, norm, sha, key, rows, check

RUN = WORK/'reader'
COUNTS = (1,1,2,4,4,4,4,4)


def bank(questions, retrieval):
    items = {}
    for q in questions:
        for k,n in zip(KS,COUNTS):
            prefix = reader_prefix(retrieval[key(q)],k)
            seed, orders = order_bank(key(q),k)
            for o,order in enumerate(orders[:n]):
                hits = [prefix[i] for i in order]
                ctx = dict(dataset=q['dataset'],split='train',qid=q['qid'],k=k,order_id=o,
                           order_seed=seed if o else None, paragraph_ids=[h['id'] for h in hits],
                           original_ranks=[h['rank'] for h in hits],g2_groups=['A'])
                items[prediction_key(ctx,'14b')] = q,hits,ctx
    return items


def resolve():
    orig = read_json(CACHE/'formal-v6-original-002/manifest.json')['config']
    g2 = read_json(OLD.parent/'manifest.json')['config']
    check(config_id(orig)==READER_CONFIG==g2['reader_config_id'] and
          config_id(g2)=='7278bcd949b9313a4c62dd3031895f601c6650ef321c5071155727d9c29fc776'
          and g2['prompt']==PROMPT and g2['deployment_sha256']==DEPLOYMENT_SHA, 'V6')
    for path,digest in (orig['source_sha256'] | g2['source_sha256']).items():
        check(sha(Path(path))==digest,path)
    env = dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,
               **{p:version(p) for p in ('transformers','tokenizers','ujson')})
    check(env==orig['environment'],env)
    sample = read_json(WORK/'samples.json')
    qs = list(rows(WORK/'questions.jsonl'))
    old = list(rows(OLD))
    validate_gold(qs)
    check(Counter(q['dataset'] for q in qs)==dict.fromkeys(('nq','triviaqa','hotpotqa','musique'),250)
          and all(q['split']=='train' for q in qs) and len(set(map(key,qs+old)))==2000
          and len(set(map(norm,qs)) - set(map(norm,old)))==1000
          and sample['questions_sha256']==sha(WORK/'questions.jsonl')
          and sample['excluded_sha256']==sha(OLD), 'pool')
    bm = read_json(WORK/'bm25/manifest.json')
    frozen = read_json(CACHE/'g1-tfds-20230601.en-001/bm25/manifest.json')['config']
    check(all(bm['config'][k]==v for k,v in frozen.items() if k not in ('questions_sha256','source_sha256'))
          and bm['config']['questions_sha256']==sample['questions_sha256'], 'BM25')
    retrieval = {key(r):r for r in rows(WORK/'bm25/retrieval.jsonl')}
    check(len(retrieval)==1000 and all(r['config_id']==bm['config_id'] for r in retrieval.values()),'hits')
    items = bank(qs,retrieval)
    check(len(items)==24000, 'key count')
    cfg = {k:g2[k] for k in ('generation','prompt','scoring_policy','deployment_sha256','seed',
                             'workers','reader_config_id')}
    cfg.update(environment=env, source=sha(Path(__file__)), counts=list(COUNTS), group='A',
               inputs={p:sha(WORK/p) for p in ('questions.jsonl','samples.json','bm25/manifest.json',
                                               'bm25/retrieval.jsonl')})
    manifest = dict(run_id=WORK.name,config=cfg,config_id=config_id(cfg))
    settings,maximum,_ = settings_for(manifest)
    spec = settings['tokenizer']
    for f,h in spec['files'].items():
        check(sha(Path(spec['path'])/f)==h,f)
    tokenizer = V6Tokenizer(load_tokenizer(spec['path']))
    return manifest, qs, items, tokenizer


def generate(j, m, items, tok, deadline):
    saved = {tuple(json.loads(k)) for k, in j.db.execute(
        """SELECT key FROM attempts WHERE kind='prediction'
           AND json_extract(record,'$.status') IN ('ok','truncated','format_error')""")}
    check(saved<=items.keys(),'unknown keys')
    if len(saved)==len(items):
        return 0
    observe = make_client(RUN,m,tok,deadline)
    start = time.monotonic()
    stats = Counter()
    failures = done = 0
    for k,item in items.items():
        if k in saved:
            continue
        try:
            result = observe(item)
        except WindowEnded:
            return 4
        row = dict(**fields(m),**item[2],reader='14b',prompt='v6',workers=1,**result)
        j.append('prediction',k,row)
        status = row['status']
        stats[status]+=1
        if status in RETRYABLE_GENERATION:
            failures+=1
            print(k,status,row['error'],flush=True)
            if failures>=3:
                return 2
            continue
        failures=0
        check(status in ('ok','format_error','truncated'),status)
        audit_prediction(row,item,tok,*settings_for(m)[:2])
        stats['refusal']+=is_refusal(row['extracted_answer'])
        stats['input']+=row['input_tokens']
        stats['output']+=row['output_tokens']
        stats['acc']+=row['acc']
        done+=1
        if done in (1,24,96) or done%100==0 or done+len(saved)==24000:
            elapsed = time.monotonic()-start
            total = done+len(saved)
            print(total,dict(stats),f'{done/elapsed:.4f} req/s ETA {(24000-total)*elapsed/done/3600:.2f} h',flush=True)
        if done==96:
            check(stats['ok']>0 and stats['output']>0 and stats['refusal']<stats['ok'],'pilot')
            export_json(RUN/'pilot.json',dict(stats))
    return 0 if done+len(saved)==24000 else 2


def audit(j,m,qs,items,tok):
    y = np.zeros((1000,8,4))
    ix = {key(q):i for i,q in enumerate(qs)}
    pending = set(items)
    counts = Counter()
    def records():
        for k,raw in j.db.execute("SELECT key,record FROM attempts WHERE kind='prediction'"):
            k = tuple(json.loads(k))
            r = json.loads(raw)
            counts[r['status']]+=1
            check(r['config_id']==m['config_id'] and k in items,'identity')
            audit_prediction(r,items[k],tok,*settings_for(m)[:2])
            if r['status'] in RETRYABLE_GENERATION:
                continue
            pending.remove(k)
            counts['refusal']+=is_refusal(r['extracted_answer'])
            counts['input']+=r['input_tokens']
            counts['output']+=r['output_tokens']
            y[ix[key(r)],KS.index(r['k']),r['order_id']] = r['acc']
            yield r
        check(not pending,len(pending))
    export_json(RUN/'predictions.jsonl',records(),lines=True)
    export_json(RUN/'summary.json',dict(counts,sha256=sha(RUN/'predictions.jsonl')))
    np.savez(WORK/"observed.npz",keys=np.array(list(ix)),observed=y)
    print(counts)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=RUN,choices=[RUN])
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--audit',action='store_true')
    mode.add_argument('--deadline-epoch',type=int)
    args=p.parse_args()
    m,qs,items,tok=resolve()
    with open_run(RUN,m,RUN.exists()) as (j,m):
        if args.prepare:
            export_json(RUN/'manifest.json',m)
            export_json(RUN/'contexts.jsonl',(v[2] for v in items.values()),lines=True)
            settings,maximum,_=settings_for(m)
            profile=input_profile(items.values(),tok,settings['context_limit'],maximum)
            export_json(RUN/'input_profile.json',profile)
            print(profile)
        elif args.audit:
            audit(j,m,qs,items,tok)
        else:
            check(read_json(RUN/'manifest.json')==m and (RUN/'input_profile.json').exists(),'prepare')
            return generate(j,m,items,tok,args.deadline_epoch)


if __name__=='__main__':
    raise SystemExit(main())
