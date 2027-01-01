"""Advanced task - scikit-learn classifiers on the SAME NLTK feature sets.

The NLTK feature dicts are turned into a sparse matrix by our own code below (one column per
feature name, in the order the training featurizer produces them). No scikit-learn vectorizer
is used, as the assignment requires. Vocabularies are still fitted on the training fold only.
"""
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.svm import LinearSVC

from .evaluation import evaluate, summarize_folds
from .features import Featurizer

CLASSIFIERS = {
    'sk_multinomial_nb': ('Multinomial NB', lambda: MultinomialNB()),
    'sk_bernoulli_nb': ('Bernoulli NB', lambda: BernoulliNB()),
    'sk_logreg': ('Logistic regression', lambda: LogisticRegression(max_iter=5000)),
    'sk_logreg_balanced': ('Logistic regression (balanced)',
                           lambda: LogisticRegression(max_iter=5000, class_weight='balanced')),
    'sk_linear_svc': ('Linear SVM', lambda: LinearSVC(max_iter=20000)),
}


def to_matrix(featurizer, docs, columns=None):
    """Feature dicts -> CSR matrix. True -> 1, False -> 0, counts kept as numbers."""
    rows, cols, vals = [], [], []
    index = {c: i for i, c in enumerate(columns)} if columns else None
    for r, d in enumerate(docs):
        fs = featurizer(d)
        if index is None:
            columns = list(fs)
            index = {c: i for i, c in enumerate(columns)}
        for name, v in fs.items():
            if v:
                rows.append(r)
                cols.append(index[name])
                vals.append(float(v))
    return csr_matrix((vals, (rows, cols)), shape=(len(docs), len(columns))), columns


def _fit_predict(clf_key, spec, res, train_docs, test_docs):
    featurizer = Featurizer(spec, res).fit(train_docs)
    X_train, columns = to_matrix(featurizer, train_docs)
    X_test, _ = to_matrix(featurizer, test_docs, columns)
    model = CLASSIFIERS[clf_key][1]()
    model.fit(X_train, [d.label for d in train_docs])
    return list(model.predict(X_test)), len(columns)


def cross_validate_sklearn(clf_key, docs, spec, res, folds):
    fold_metrics, n_features = [], None
    for test_idx in folds:
        test_set = set(test_idx)
        train_docs = [d for i, d in enumerate(docs) if i not in test_set]
        test_docs = [docs[i] for i in test_idx]
        pred, n_features = _fit_predict(clf_key, spec, res, train_docs, test_docs)
        fold_metrics.append(evaluate([d.label for d in test_docs], pred))
    result = summarize_folds(fold_metrics)
    result['n_features'] = n_features
    return result


def heldout_sklearn(clf_key, train_docs, test_docs, spec, res):
    pred, n_features = _fit_predict(clf_key, spec, res, train_docs, test_docs)
    result = evaluate([d.label for d in test_docs], pred)
    result['n_features'] = n_features
    return result, pred
