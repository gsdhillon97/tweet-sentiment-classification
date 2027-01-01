"""Run every experiment of the NLP final project and write all numbers to results/.

    python run_all.py                  run every experiment (about 25 minutes on 16 cores)
    python run_all.py --workers 2      same, with a set number of worker processes
                                       (default: one fewer than the CPU count, at most 15)
    python run_all.py --tables-only    rebuild results/summary_tables.md from the saved JSON

Stages (each stage runs its jobs in parallel; later stages use the winners of earlier ones):
  A  pre-processing       unigram BOW (2,000 words) under 5 pre-processing pipelines
  B  vocabulary size      500 / 1,000 / 2,000 / 3,000 / 5,000 most frequent words
  C  single features      each feature function added to the tuned unigram baseline
  D  combinations         lab-only combination, all-features combination, ablation, best set
  E  held-out test        every NLTK feature set retrained on all 8,178 training tweets,
                          tested once on the 1,409 separate dev tweets
  F  classifier compare   scikit-learn classifiers on the baseline and best feature sets

Everything is seeded (seed 42, 5 stratified folds) so a rerun reproduces every number.
"""
import contextlib
import io
import json
import os
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from scipy.stats import binomtest  # noqa: E402

from src.data import (DEV_PATH, LABELS, PREPROCESSING, TRAIN_PATH, TWITTER_NEGATION,  # noqa: E402
                      build_docs, is_negation, read_tweets)
from src.evaluation import N_FOLDS, SEED, heldout_nb  # noqa: E402
from src.experiments import (ALL_STATIC, NEG_NEXT_LAB, NEG_NEXT_TWITTER, NEG_PUNCT_TWITTER,  # noqa: E402
                             NEG_WINDOW3_TWITTER, _STATE, ensure_pos_cache, get_docs, init_worker,
                             run_job, spec)
from src.features import SCOPE_END_RE, SCOPE_END_WORDS, twitter_style_features  # noqa: E402
from src.sklearn_models import CLASSIFIERS  # noqa: E402

RESULTS = os.path.join(ROOT, 'results')
PRIVATE = os.path.join(RESULTS, 'private')      # holds tweet text -> git-ignored (Twitter terms)
LOG_PATH = os.path.join(RESULTS, 'run_log.txt')

GROUP_TITLES = {'A': 'Pre-processing', 'B': 'Vocabulary size', 'C': 'Single feature functions',
                'D': 'Combined feature sets and ablation'}


def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def run_stage(pool, jobs, title):
    log(f'--- {title}: {len(jobs)} jobs')
    t0 = time.time()
    futures = {pool.submit(run_job, j): i for i, j in enumerate(jobs)}
    out = [None] * len(jobs)
    for fut in as_completed(futures):
        r = fut.result()
        out[futures[fut]] = r
        log(f"   {r['kind']:<10} {r['name']:<26} macroF1 {r['macro_f1']:.4f}  F1pn {r['f1_pn']:.4f}"
            f"  acc {r['accuracy']:.4f}  ({r['seconds']}s)")
    log(f'    stage done in {time.time() - t0:.0f}s')
    return out


def cv_job(name, group, prep, feature_spec, description, origin):
    return {'kind': 'cv_nb', 'name': name, 'group': group, 'prep': prep, 'spec': feature_spec,
            'description': description, 'origin': origin}


def best_by(rows, key='macro_f1'):
    return max(rows, key=lambda r: r[key])


def add_comparison(rows, reference):
    """Paired comparison with a reference row on the same folds."""
    for r in rows:
        r['reference'] = reference['name']
        r['delta_macro_f1'] = r['macro_f1'] - reference['macro_f1']
        r['delta_f1_pn'] = r['f1_pn'] - reference['f1_pn']
        r['fold_wins'] = sum(a > b for a, b in zip(r['macro_f1_folds'], reference['macro_f1_folds']))


# ------------------------------------------------------------------------------ data summary

def describe_data(train, dev, counts_train, counts_dev):
    docs = build_docs(train, 'normalized')
    style = [twitter_style_features(d) for d in docs]
    n = len(docs)

    def pct(flags):
        return 100 * sum(flags) / len(flags)

    by_label = {lab: [s for s, d in zip(style, docs) if d.label == lab] for lab in LABELS}
    scope_lengths, reaches_end, negated_tweets = [], [], 0
    for d in docs:
        words, found = d.words, False
        for i, w in enumerate(words):
            if is_negation(w, TWITTER_NEGATION):
                found = True
                j = i + 1
                while j < len(words) and not (SCOPE_END_RE.match(words[j]) or words[j] in SCOPE_END_WORDS):
                    j += 1
                scope_lengths.append(j - i - 1)
                reaches_end.append(j == len(words))
        negated_tweets += found
    dev_texts_in_train = len({t.text for t in dev} & {t.text for t in train})
    return {
        'train': dict(counts_train, usable=len(train), labels=dict(Counter(t.label for t in train)),
                      raw_labels=dict(Counter(t.raw_label for t in train))),
        'dev': dict(counts_dev, usable=len(dev), labels=dict(Counter(t.label for t in dev)),
                    raw_labels=dict(Counter(t.raw_label for t in dev))),
        'dev_texts_also_in_train': dev_texts_in_train,
        'tokens_per_tweet_mean': statistics.mean(len(t.tokens) for t in train),
        'pct_tweets_with': {
            'positive_emoticon': pct([s['emo_pos'] > 0 for s in style]),
            'negative_emoticon': pct([s['emo_neg'] > 0 for s in style]),
            'url': pct([s['has_url'] for s in style]),
            'mention': pct([s['has_mention'] for s in style]),
            'hashtag': pct([s['hashtags'] > 0 for s in style]),
            'allcaps_word': pct([s['allcaps'] > 0 for s in style]),
            'elongated_word': pct([s['elongated'] > 0 for s in style]),
            'exclamation': pct([s['exclaim'] > 0 for s in style]),
            'negation_word': 100 * negated_tweets / n,
        },
        'pct_by_label': {lab: {'positive_emoticon': pct([s['emo_pos'] > 0 for s in rows]),
                               'negative_emoticon': pct([s['emo_neg'] > 0 for s in rows]),
                               'url': pct([s['has_url'] for s in rows]),
                               'exclamation': pct([s['exclaim'] > 0 for s in rows])}
                         for lab, rows in by_label.items()},
        'negation_scope_to_punct': {
            'negation_occurrences': len(scope_lengths),
            'mean_scope_words': statistics.mean(scope_lengths),
            'median_scope_words': statistics.median(scope_lengths),
            'pct_scope_runs_to_end_of_tweet': 100 * sum(reaches_end) / len(reaches_end),
        },
        'distinct_words_by_preprocessing': {
            prep: len({w for d in build_docs(train, prep) for w in d.words}) for prep in PREPROCESSING},
    }


# ------------------------------------------------------------------------------ tables

def fmt(x):
    return f'{x:.3f}'


def write_tables(cv_rows, heldout, sk_rows, choices, path):
    ho = {r['name']: r for r in heldout}
    lines = ['# Result tables (generated by run_all.py)', '',
             f"Seed {SEED}, {N_FOLDS}-fold stratified CV on {choices['n_train']} training tweets; "
             f"held-out = trained on all training tweets, tested on {choices['n_dev']} dev tweets.", '']
    for g, title in GROUP_TITLES.items():
        rows = [r for r in cv_rows if r['group'] == g]
        lines += [f'## {g}. {title}', '',
                  '| Feature set | Origin | #feat | Macro P | Macro R | Macro F1 (sd) | F1 pos | F1 neg | F1 neu'
                  ' | Acc | SemEval F1pn | vs ref | Fold wins | Held-out macro F1 | Held-out F1pn |',
                  '|' + '---|' * 15]
        for r in rows:
            h = ho.get(r['name'], {})
            pc = r['per_class']
            lines.append(
                f"| {r['name']} | {r['origin']} | {r['n_features']} | {fmt(r['macro_precision'])} | "
                f"{fmt(r['macro_recall'])} | {fmt(r['macro_f1'])} ({r['macro_f1_std']:.3f}) | "
                f"{fmt(pc['pos']['f1'])} | {fmt(pc['neg']['f1'])} | {fmt(pc['neu']['f1'])} | "
                f"{fmt(r['accuracy'])} | {fmt(r['f1_pn'])} | {r['delta_macro_f1']:+.3f} | "
                f"{r['fold_wins']}/{N_FOLDS} | {fmt(h.get('macro_f1', float('nan')))} | "
                f"{fmt(h.get('f1_pn', float('nan')))} |")
        lines.append('')
    lines += ['## F. Classifier comparison', '',
              '| Feature set | Classifier | CV macro F1 (sd) | CV F1 neg | CV recall neg | Held-out macro F1 | '
              'Held-out F1pn | Held-out recall neg |', '|' + '---|' * 8]
    for r in sk_rows:
        lines.append(f"| {r['feature_set']} | {r['classifier']} | {fmt(r['cv']['macro_f1'])} "
                     f"({r['cv']['macro_f1_std']:.3f}) | {fmt(r['cv']['per_class']['neg']['f1'])} | "
                     f"{fmt(r['cv']['per_class']['neg']['recall'])} | {fmt(r['heldout']['macro_f1'])} | "
                     f"{fmt(r['heldout']['f1_pn'])} | {fmt(r['heldout']['per_class']['neg']['recall'])} |")
    lines.append('')

    # ---- every evaluation measure for every model: per-class P / R / F1, accuracy, confusion matrices
    named_ho = [(r['name'], ho[r['name']]) for r in cv_rows if r['name'] in ho]
    lines += ['## Per-class precision, recall and F1: cross-validation, NLTK Naive Bayes', '',
              f'Mean over the {N_FOLDS} folds; Acc = accuracy.', '']
    lines += per_class_table([(r['name'], r) for r in cv_rows])
    lines += ['## Per-class precision, recall and F1: held-out dev set, NLTK Naive Bayes', '']
    lines += per_class_table(named_ho)
    lines += ['## Confusion matrices: NLTK Naive Bayes', '',
              f'Rows = gold label, columns = predicted label. CV matrices are summed over the {N_FOLDS} '
              f"folds, so each of the {choices['n_train']} training tweets appears once; held-out matrices "
              f"cover the {choices['n_dev']} dev tweets.", '']
    for r in cv_rows:
        panels = [('CV', r['confusion'])]
        if r['name'] in ho:
            panels.append(('Held-out', ho[r['name']]['confusion']))
        lines += [f"**{r['name']}**", ''] + confusion_table(panels)
    lines += ['## Classifier comparison: per-class scores and confusion matrices', '']
    for split, key in (('cross-validation (mean over folds)', 'cv'), ('held-out dev set', 'heldout')):
        lines += [f'Per-class scores, {split}:', '']
        lines += per_class_table([(f"{r['feature_set']} / {r['classifier']}", r[key]) for r in sk_rows],
                                 first='Feature set / classifier')
    for r in sk_rows:
        lines += [f"**{r['feature_set']} / {r['classifier']}**", '']
        lines += confusion_table([('CV', r['cv']['confusion']), ('Held-out', r['heldout']['confusion'])])
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


PC_METRICS = (('precision', 'P'), ('recall', 'R'), ('f1', 'F1'))


def per_class_table(named_rows, first='Feature set'):
    """One row per model: accuracy, then precision, recall and F1 for each class."""
    lines = [f'| {first} | Acc | ' + ' | '.join(f'{m} {c}' for c in LABELS for _, m in PC_METRICS) + ' |',
             '|' + '---|' * (2 + len(LABELS) * len(PC_METRICS))]
    for name, r in named_rows:
        pc = r['per_class']
        cells = [fmt(r['accuracy'])] + [fmt(pc[c][k]) for c in LABELS for k, _ in PC_METRICS]
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    return lines + ['']


def confusion_table(panels):
    """Confusion matrices side by side; panels = [(title, matrix)], rows = gold, columns = predicted."""
    lines = ['| Gold / predicted | ' + ' | '.join(f'{t}: {p}' for t, _ in panels for p in LABELS) + ' |',
             '|' + '---|' * (1 + len(LABELS) * len(panels))]
    for i, gold in enumerate(LABELS):
        lines.append(f'| {gold} | ' + ' | '.join(str(n) for _, m in panels for n in m[i]) + ' |')
    return lines + ['']


def headline(cv_rows, heldout, best_name):
    """Console summary: every measure and the confusion matrix for the baseline and the best set."""
    cv, ho = {r['name']: r for r in cv_rows}, {r['name']: r for r in heldout}
    out = [f'--- headline: baseline_unigram vs {best_name} (rows = gold, columns = predicted)']
    for name in ('baseline_unigram', best_name):
        for split, r in ((f'CV, mean of {N_FOLDS} folds, confusion summed', cv[name]),
                         ('held-out dev set', ho[name])):
            out.append(f"{name} ({split}): accuracy {r['accuracy']:.4f}  macro P {r['macro_precision']:.4f}  "
                       f"macro R {r['macro_recall']:.4f}  macro F1 {r['macro_f1']:.4f}  F1pn {r['f1_pn']:.4f}")
            out.append('          P      R      F1     |  pred ' + ''.join(f'{p:>7}' for p in LABELS))
            for i, c in enumerate(LABELS):
                pc = r['per_class'][c]
                out.append(f"   {c}  {pc['precision']:.3f}  {pc['recall']:.3f}  {pc['f1']:.3f}  |  gold "
                           + ''.join(f'{n:>7}' for n in r['confusion'][i]))
    return out


def slim(row):
    """Drop per-fold lists and predictions for the compact JSON."""
    return {k: v for k, v in row.items() if k != 'predictions'}


# ------------------------------------------------------------------------------ main

def main(workers=None):
    t_start = time.time()
    os.makedirs(PRIVATE, exist_ok=True)
    if os.path.exists(LOG_PATH):
        os.remove(LOG_PATH)
    train, counts_train = read_tweets(TRAIN_PATH)
    dev, counts_dev = read_tweets(DEV_PATH)
    log(f'train {counts_train} -> {len(train)} usable; dev {counts_dev} -> {len(dev)} usable')
    ensure_pos_cache(train, dev)
    data_summary = describe_data(train, dev, counts_train, counts_dev)
    with open(os.path.join(RESULTS, 'data_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(data_summary, f, indent=2)

    if workers is None:
        workers = max(1, min(15, (os.cpu_count() or 2) - 1))
    log(f'{workers} worker processes')
    choices ={'seed': SEED, 'folds': N_FOLDS, 'n_train': len(train), 'n_dev': len(dev)}
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        # ---- A: pre-processing
        a_desc = {'lower': 'TweetTokenizer + lower-case (course template)',
                  'normalized': '+ URL/@user placeholders, # removed, elongations shortened',
                  'normalized_stop': '+ remove course Twitter stop words',
                  'normalized_stop_keepneg': '+ remove stop words but keep negation words',
                  'normalized_nopunct': '+ remove punctuation-only tokens (incl. emoticons)'}
        a_rows = run_stage(pool, [cv_job(f'prep_{p}', 'A', p, spec(2000), a_desc[p], 'pre-processing')
                                  for p in PREPROCESSING], 'A pre-processing')
        template = a_rows[0]
        add_comparison(a_rows, template)
        # simplest pipeline (listed first) within 0.005 macro-F1 of the best
        top = best_by(a_rows)['macro_f1']
        prep = next(r['prep'] for r in a_rows if r['macro_f1'] >= top - 0.005)
        choices['preprocessing'] = prep

        # ---- B: vocabulary size
        sizes = [500, 1000, 2000, 3000, 5000]
        b_jobs = [cv_job(f'vocab_{n}', 'B', prep, spec(n), f'top {n:,} words', 'lab') for n in sizes if n != 2000]
        b_rows = run_stage(pool, b_jobs, 'B vocabulary size')
        reused = dict(next(r for r in a_rows if r['prep'] == prep), name='vocab_2000', group='B',
                      description='top 2,000 words', origin='lab')
        b_rows = sorted(b_rows + [reused], key=lambda r: r['spec']['vocab'])
        add_comparison(b_rows, template)
        top = best_by(b_rows)['macro_f1']
        vocab = min(r['spec']['vocab'] for r in b_rows if r['macro_f1'] >= top - 0.005)
        choices['vocab'] = vocab
        baseline = dict(next(r for r in b_rows if r['spec']['vocab'] == vocab))
        log(f'    chosen pre-processing = {prep}, vocabulary = {vocab}')

        # ---- C: single feature functions on top of the tuned baseline
        c_defs = [
            ('neg_next_lab', spec(vocab, NEG_NEXT_LAB), 'NOT_ on the next word, lab negation list', 'lab'),
            ('neg_next_twitter', spec(vocab, NEG_NEXT_TWITTER), 'NOT_ on the next word, Twitter negation list', 'new'),
            ('neg_punct_twitter', spec(vocab, NEG_PUNCT_TWITTER), 'NOT_ scope to next punctuation, Twitter list', 'new'),
            ('neg_window3_twitter', spec(vocab, NEG_WINDOW3_TWITTER), 'NOT_ scope to punctuation, max 3 words', 'new'),
            ('bigrams_chisq', spec(vocab, bigrams=500), '+ 500 bigrams ranked by chi-square', 'lab'),
            ('bigrams_freq', spec(vocab, bigrams=500, bigram_method='freq'), '+ 500 most frequent bigrams', 'new'),
            ('pos_counts', spec(vocab, static=['pos']), '+ noun/verb/adj/adverb counts', 'lab'),
            ('subjectivity', spec(vocab, static=['subjectivity']), '+ Subjectivity lexicon counts', 'lab'),
            ('liwc', spec(vocab, static=['liwc']), '+ 8 LIWC category counts', 'new'),
            ('opinion_lexicon', spec(vocab, static=['opinion']), '+ Bing Liu opinion lexicon counts', 'additional lexicon'),
            ('vader', spec(vocab, static=['vader']), '+ VADER compound score (5 bins)', 'additional lexicon'),
            ('twitter_style', spec(vocab, static=['twitter']), '+ emoticons, caps, elongation, !, ?, #, links', 'new'),
            ('lexicon_vote', spec(vocab, static=['lexvote']), '+ negation-aware vote of 3 lexicons', 'new'),
        ]
        c_rows = run_stage(pool, [cv_job(n, 'C', prep, s, d, o) for n, s, d, o in c_defs], 'C single features')
        neg_rows = [r for r in c_rows if r['name'].startswith('neg_')]
        best_neg = best_by(neg_rows)
        best_bigram = best_by([r for r in c_rows if r['name'].startswith('bigrams_')])
        choices['negation'] = best_neg['name']
        choices['bigrams'] = best_bigram['name']

        # ---- D: combinations, ablation and greedy backward elimination
        all_spec = spec(vocab, best_neg['spec']['negation'], 500, best_bigram['spec']['bigram_method'], ALL_STATIC)
        components = ['negation', 'bigrams'] + ALL_STATIC

        def without(base_spec, comp):
            s = json.loads(json.dumps(base_spec))
            if comp == 'negation':
                s['negation'] = None
            elif comp == 'bigrams':
                s['bigrams'] = 0
            else:
                s['static'] = [g for g in s['static'] if g != comp]
            return s

        def ablation_job(name, base_spec, comp, removed_before):
            job = cv_job(name, 'D', prep, without(base_spec, comp),
                         'combined_all without ' + ', '.join(removed_before + [comp]), 'ablation')
            job['removed'] = comp
            return job

        d_jobs = [cv_job('combined_lab', 'D', prep, spec(vocab, bigrams=500, static=['pos', 'subjectivity']),
                         'unigrams + chi-sq bigrams + POS counts + Subjectivity (lab features only)', 'lab combination'),
                  cv_job('combined_all', 'D', prep, all_spec, 'every feature function together', 'combination')]
        d_jobs += [ablation_job(f'ablate_{c}', all_spec, c, []) for c in components]
        d_rows = run_stage(pool, d_jobs, 'D combinations and ablation (round 1)')
        combined_all = next(r for r in d_rows if r['name'] == 'combined_all')
        round_rows = [r for r in d_rows if r['name'].startswith('ablate_')]
        harmful = [r['removed'] for r in round_rows if r['macro_f1'] > combined_all['macro_f1']]
        choices['harmful_in_round_1'] = harmful

        # Greedy backward elimination: drop only the single most harmful component, re-run the
        # ablation on what is left, and repeat until no removal raises macro-F1. Components can be
        # redundant with each other, so dropping every "harmful" one at once is also run, to show why
        # it is the wrong rule.
        current, current_spec, removed, rnd, elimination = combined_all, all_spec, [], 1, []
        extra = []
        if len(harmful) > 1:
            s = all_spec
            for c in harmful:
                s = without(s, c)
            extra.append(cv_job('combined_drop_all_harmful', 'D', prep, s,
                                'combined_all minus ' + ', '.join(harmful) + ' at once', 'ablation'))
        while True:
            cand = best_by(round_rows)
            elimination.append({'round': rnd, 'macro_f1_before': current['macro_f1'],
                                'best_removal': cand['removed'], 'macro_f1_after': cand['macro_f1'],
                                'removed': cand['macro_f1'] > current['macro_f1']})
            if cand['macro_f1'] <= current['macro_f1']:
                break
            removed.append(cand['removed'])
            current, current_spec = cand, cand['spec']
            remaining = [c for c in components if c not in removed]
            if len(remaining) < 2:
                break
            rnd += 1
            jobs = [ablation_job(f'ablate_r{rnd}_{c}', current_spec, c, removed) for c in remaining] + extra
            out = run_stage(pool, jobs, f'D greedy elimination round {rnd}')
            d_rows += out
            round_rows = [r for r in out if r['name'].startswith('ablate_')]
            extra = []
        if extra:
            d_rows += run_stage(pool, extra, 'D drop all harmful at once')
        choices['elimination'] = elimination
        choices['removed_components'] = removed
        best = dict(current, name='combined_best', origin='best combination',
                    description=('combined_all minus ' + ', '.join(removed)) if removed
                    else 'combined_all (no removal helped)')
        d_rows.append(best)
        choices['best_feature_set'] = best['name']
        choices['best_spec'] = best['spec']

        baseline_row = dict(baseline, name='baseline_unigram', group='C', origin='baseline',
                            description=f'tuned unigram baseline ({prep}, {vocab:,} words)')
        c_rows = [baseline_row] + c_rows
        add_comparison(c_rows + d_rows, baseline)
        cv_rows = a_rows + b_rows + c_rows + d_rows

        # ---- E: held-out test on the dev set for every feature set
        seen, ho_jobs = set(), []
        for r in cv_rows:
            if r['name'] in seen:
                continue
            seen.add(r['name'])
            ho_jobs.append(dict({k: r[k] for k in ('name', 'group', 'prep', 'spec', 'description', 'origin')},
                                kind='heldout_nb'))
        heldout = run_stage(pool, ho_jobs, 'E held-out dev test')

        # ---- F: scikit-learn classifiers on the baseline and best feature sets
        f_jobs = []
        for fs_name, fs_spec in (('baseline_unigram', baseline['spec']), (best['name'], best['spec'])):
            for clf in CLASSIFIERS:
                for kind in ('cv_sk', 'heldout_sk'):
                    f_jobs.append({'kind': kind, 'name': f'{fs_name}|{clf}', 'feature_set': fs_name, 'clf': clf,
                                   'prep': prep, 'spec': fs_spec})
        f_out = run_stage(pool, f_jobs, 'F scikit-learn classifiers')

    # ---- classifier comparison table (NLTK NB rows come from stages C/D/E)
    ho_by_name = {r['name']: r for r in heldout}
    cv_by_name = {r['name']: r for r in cv_rows}
    sk_rows = []
    for fs_name in ('baseline_unigram', best['name']):
        sk_rows.append({'feature_set': fs_name, 'classifier': 'NLTK Naive Bayes', 'clf': 'nltk_nb',
                        'cv': cv_by_name[fs_name], 'heldout': ho_by_name[fs_name]})
        for clf, (label, _) in CLASSIFIERS.items():
            cv = next(r for r in f_out if r['kind'] == 'cv_sk' and r['name'] == f'{fs_name}|{clf}')
            ho = next(r for r in f_out if r['kind'] == 'heldout_sk' and r['name'] == f'{fs_name}|{clf}')
            sk_rows.append({'feature_set': fs_name, 'classifier': label, 'clf': clf, 'cv': cv, 'heldout': ho})

    # ---- McNemar test: baseline vs best on the same 1,409 held-out tweets
    gold = [t.label for t in dev]
    p_base, p_best = ho_by_name['baseline_unigram']['predictions'], ho_by_name[best['name']]['predictions']
    only_base = sum(b == g != p for g, b, p in zip(gold, p_base, p_best))
    only_best = sum(p == g != b for g, b, p in zip(gold, p_base, p_best))
    choices['mcnemar_baseline_vs_best'] = {
        'baseline_right_best_wrong': only_base, 'best_right_baseline_wrong': only_best,
        'p_value': binomtest(only_best, only_base + only_best, 0.5).pvalue}

    # ---- most informative features + error examples for the best NB model (main process)
    init_worker()
    result, classifier, featurizer, pred = heldout_nb(get_docs('train', prep), get_docs('dev', prep),
                                                      best['spec'], _STATE['res'])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        classifier.show_most_informative_features(40)
    with open(os.path.join(RESULTS, 'most_informative_features.txt'), 'w', encoding='utf-8') as f:
        f.write(f"NLTK Naive Bayes, feature set {best['name']}, trained on all training tweets\n\n")
        f.write(buf.getvalue())
    examples = {}
    for g_lab in LABELS:
        for p_lab in LABELS:
            if g_lab != p_lab:
                examples[f'gold_{g_lab}_pred_{p_lab}'] = [
                    t.text for t, p in zip(dev, pred) if t.label == g_lab and p == p_lab][:8]
    with open(os.path.join(PRIVATE, 'error_examples.json'), 'w', encoding='utf-8') as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)

    # ---- write everything
    for name, rows in (('cv_results.json', [slim(r) for r in cv_rows]),
                       ('heldout_results.json', [slim(r) for r in heldout]),
                       ('classifier_comparison.json', [{**r, 'cv': slim(r['cv']), 'heldout': slim(r['heldout'])}
                                                       for r in sk_rows]),
                       ('choices.json', choices)):
        with open(os.path.join(RESULTS, name), 'w', encoding='utf-8') as f:
            json.dump(rows, f, indent=2)
    write_tables(cv_rows, heldout, sk_rows, choices, os.path.join(RESULTS, 'summary_tables.md'))
    for line in headline(cv_rows, heldout, best['name']):
        log(line)
    log(f'choices: {json.dumps(choices)}')
    log(f'all done in {(time.time() - t_start) / 60:.1f} min')


def tables_only():
    """Rebuild summary_tables.md from the saved results/*.json without rerunning any experiment."""
    def load(name):
        with open(os.path.join(RESULTS, name), encoding='utf-8') as f:
            return json.load(f)
    cv_rows, heldout = load('cv_results.json'), load('heldout_results.json')
    sk_rows, choices = load('classifier_comparison.json'), load('choices.json')
    write_tables(cv_rows, heldout, sk_rows, choices, os.path.join(RESULTS, 'summary_tables.md'))
    print('\n'.join(headline(cv_rows, heldout, choices['best_feature_set'])))


if __name__ == '__main__':
    args = sys.argv[1:]
    if '--tables-only' in args:
        tables_only()
    else:
        main(int(args[args.index('--workers') + 1]) if '--workers' in args else None)
