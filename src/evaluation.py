"""Evaluation: seeded stratified k-fold cross-validation and per-class precision / recall / F1.

This replaces eval_measures() from the course template, which
  1. swaps precision and recall (recall = TP/(TP+FP) is really precision),
  2. returns 0 for all three scores whenever FP == 0 or FN == 0 (a perfect-precision class scores 0),
  3. labels a support-weighted average as "micro average",
  4. shuffles without a seed, so two runs never give the same numbers.
"""
import random
import statistics

import nltk

from .data import LABELS
from .features import Featurizer

SEED = 42
N_FOLDS = 5


def stratified_folds(labels, k=N_FOLDS, seed=SEED):
    """Split indices into k folds that each keep the overall pos/neg/neu proportions."""
    rng = random.Random(seed)
    by_label = {}
    for i, lab in enumerate(labels):
        by_label.setdefault(lab, []).append(i)
    folds = [[] for _ in range(k)]
    offset = 0
    for lab in sorted(by_label):
        idx = list(by_label[lab])
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[(j + offset) % k].append(i)
        offset += len(idx)
    return [sorted(f) for f in folds]


def confusion_matrix(gold, pred, labels=LABELS):
    """rows = gold label, columns = predicted label, in the order of `labels`."""
    pos = {lab: i for i, lab in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred):
        m[pos[g]][pos[p]] += 1
    return m


def evaluate(gold, pred, labels=LABELS):
    per_class = {}
    for lab in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred) if g == lab and p != lab)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[lab] = {'precision': precision, 'recall': recall, 'f1': f1, 'support': tp + fn}
    n = len(gold)
    macro = {m: sum(per_class[l][m] for l in labels) / len(labels) for m in ('precision', 'recall', 'f1')}
    weighted_f1 = sum(per_class[l]['f1'] * per_class[l]['support'] for l in labels) / n
    return {
        'accuracy': sum(g == p for g, p in zip(gold, pred)) / n,
        'macro_precision': macro['precision'],
        'macro_recall': macro['recall'],
        'macro_f1': macro['f1'],
        'weighted_f1': weighted_f1,
        # official SemEval 2014 Task B score: mean F1 of the positive and negative classes
        'f1_pn': (per_class['pos']['f1'] + per_class['neg']['f1']) / 2,
        'per_class': per_class,
        'confusion': confusion_matrix(gold, pred, labels),
    }


def summarize_folds(fold_metrics, labels=LABELS):
    """Mean and standard deviation across folds; confusion matrices are summed."""
    keys = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1', 'f1_pn']
    out = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        out[k] = statistics.mean(vals)
        out[k + '_std'] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out[k + '_folds'] = vals
    out['per_class'] = {
        lab: {m: statistics.mean(f['per_class'][lab][m] for f in fold_metrics)
              for m in ('precision', 'recall', 'f1')} for lab in labels}
    for lab in labels:
        out['per_class'][lab]['support'] = sum(f['per_class'][lab]['support'] for f in fold_metrics)
    size = len(labels)
    out['confusion'] = [[sum(f['confusion'][r][c] for f in fold_metrics) for c in range(size)]
                        for r in range(size)]
    return out


def train_nltk_nb(featurizer, train_docs):
    # a generator keeps memory low: NLTK's trainer reads the feature sets in one pass
    return nltk.NaiveBayesClassifier.train((featurizer(d), d.label) for d in train_docs)


def cross_validate_nb(docs, spec, res, folds):
    """Cross-validate the NLTK Naive Bayes classifier on one feature-set spec."""
    fold_metrics, n_features = [], None
    for k, test_idx in enumerate(folds):
        test_set = set(test_idx)
        train_docs = [d for i, d in enumerate(docs) if i not in test_set]
        test_docs = [docs[i] for i in test_idx]
        featurizer = Featurizer(spec, res).fit(train_docs)
        classifier = train_nltk_nb(featurizer, train_docs)
        pred = [classifier.classify(featurizer(d)) for d in test_docs]
        fold_metrics.append(evaluate([d.label for d in test_docs], pred))
        if n_features is None:
            n_features = len(featurizer(train_docs[0]))
    result = summarize_folds(fold_metrics)
    result['n_features'] = n_features
    return result


def heldout_nb(train_docs, test_docs, spec, res):
    """Train on the whole training set, test once on the separate dev set.
    The vocabularies come from the training set only and are reused for the test tweets."""
    featurizer = Featurizer(spec, res).fit(train_docs)
    classifier = train_nltk_nb(featurizer, train_docs)
    pred = [classifier.classify(featurizer(d)) for d in test_docs]
    result = evaluate([d.label for d in test_docs], pred)
    result['n_features'] = len(featurizer(train_docs[0]))
    return result, classifier, featurizer, pred
