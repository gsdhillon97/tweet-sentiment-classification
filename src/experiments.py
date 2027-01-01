"""Feature-set specs and the job runner used by run_all.py (jobs run in parallel processes)."""
import json
import os
import time

import nltk

from . import sklearn_models
from .data import DATA_DIR, DEV_PATH, TRAIN_PATH, build_docs, read_tweets
from .evaluation import cross_validate_nb, heldout_nb, stratified_folds
from .lexicons import Resources

POS_CACHE = os.path.join(DATA_DIR, 'cache', 'pos_tags.json')

# negation representations compared in experiment group C
NEG_NEXT_LAB = {'words': 'lab', 'scope': 'next'}
NEG_NEXT_TWITTER = {'words': 'twitter', 'scope': 'next'}
NEG_PUNCT_TWITTER = {'words': 'twitter', 'scope': 'punct'}
NEG_WINDOW3_TWITTER = {'words': 'twitter', 'scope': 'punct', 'window': 3}

ALL_STATIC = ['pos', 'subjectivity', 'liwc', 'opinion', 'vader', 'twitter', 'lexvote']


def spec(vocab, negation=None, bigrams=0, bigram_method='chi_sq', static=()):
    return {'vocab': vocab, 'negation': negation, 'bigrams': bigrams,
            'bigram_method': bigram_method, 'static': list(static)}


def ensure_pos_cache(train, dev):
    """POS-tag every tweet once (NLTK averaged perceptron tagger on the cased tokens)."""
    if os.path.exists(POS_CACHE):
        with open(POS_CACHE, encoding='utf-8') as f:
            cache = json.load(f)
        if len(cache.get('train', [])) == len(train) and len(cache.get('dev', [])) == len(dev):
            return
    os.makedirs(os.path.dirname(POS_CACHE), exist_ok=True)
    cache = {'train': nltk.pos_tag_sents([t.tokens for t in train]),
             'dev': nltk.pos_tag_sents([t.tokens for t in dev])}
    with open(POS_CACHE, 'w', encoding='utf-8') as f:
        json.dump(cache, f)


_STATE = {}


def init_worker():
    train, _ = read_tweets(TRAIN_PATH)
    dev, _ = read_tweets(DEV_PATH)
    with open(POS_CACHE, encoding='utf-8') as f:
        cache = json.load(f)
    _STATE.update(
        train=train, dev=dev, res=Resources(), docs={},
        pos={split: [[tuple(p) for p in sent] for sent in cache[split]] for split in ('train', 'dev')},
        folds=stratified_folds([t.label for t in train]))


def get_docs(split, prep):
    key = (split, prep)
    if key not in _STATE['docs']:
        _STATE['docs'][key] = build_docs(_STATE[split], prep, _STATE['pos'][split])
    return _STATE['docs'][key]


def run_job(job):
    """job: {'kind', 'name', 'prep', 'spec', ...}. Returns the job dict plus its metrics."""
    t0 = time.time()
    res, kind = _STATE['res'], job['kind']
    train_docs = get_docs('train', job['prep'])
    out = dict(job)
    if kind == 'cv_nb':
        out.update(cross_validate_nb(train_docs, job['spec'], res, _STATE['folds']))
    elif kind == 'heldout_nb':
        result, _, _, pred = heldout_nb(train_docs, get_docs('dev', job['prep']), job['spec'], res)
        out.update(result)
        out['predictions'] = pred
    elif kind == 'cv_sk':
        out.update(sklearn_models.cross_validate_sklearn(job['clf'], train_docs, job['spec'], res,
                                                         _STATE['folds']))
    elif kind == 'heldout_sk':
        result, pred = sklearn_models.heldout_sklearn(job['clf'], train_docs, get_docs('dev', job['prep']),
                                                      job['spec'], res)
        out.update(result)
        out['predictions'] = pred
    else:
        raise ValueError(kind)
    out['seconds'] = round(time.time() - t0, 1)
    return out
