import unicodedata
from pathlib import Path
from ...g1_samples import jsonl as rows, sha256 as sha, question_key as key

def check(condition, message):
    if not condition:
        raise ValueError(message)
CACHE = Path('tokenes_r/cache')
WORK = CACHE/'learning_curve-2000'
OLD = CACHE/'formal-v6-g0-g2-001/questions.jsonl'


def norm(q):
    return ' '.join(unicodedata.normalize('NFKC', q['question']).casefold().split()).rstrip(' ?!.')
