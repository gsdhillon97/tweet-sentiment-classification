"""Check the dev results in the report and slides 15–17.

Run python verify_dev_results.py from the folder containing run_all.py
after the main run. An optional argument specifies the project directory.
The script prints aggregate results only. It writes no tweet data.
"""
import json
from pathlib import Path
import sys

import numpy as np


def paired_bootstrap(gold, baseline, selected, labels):
    """Resample counts of (gold, baseline, selected) triples, keeping pairs intact."""
    ids = {label: i for i, label in enumerate(labels)}
    counts = np.zeros((len(labels),) * 3, dtype=int)
    for actual, first, second in zip(gold, baseline, selected, strict=True):
        counts[ids[actual], ids[first], ids[second]] += 1
    # Identical triples are exchangeable under row resampling.
    rng = np.random.default_rng(42)
    draws = rng.multinomial(len(gold), counts.ravel() / len(gold), size=10000)
    draws = draws.reshape((-1,) + counts.shape)

    def macro_f1(matrices):
        twice_tp = 2.0 * np.diagonal(matrices, axis1=1, axis2=2)
        denominator = matrices.sum(axis=1) + matrices.sum(axis=2)
        return np.divide(twice_tp, denominator, out=np.zeros_like(twice_tp),
                         where=denominator != 0).mean(axis=1)

    gain = macro_f1(draws.sum(axis=2)) - macro_f1(draws.sum(axis=3))
    return np.quantile(gain, [0.025, 0.975]).tolist()


def main(project):
    sys.path.insert(0, str(project))
    from src.data import LABELS, TRAIN_PATH, DEV_PATH, read_tweets
    from src.experiments import init_worker, get_docs, _STATE
    from src.evaluation import heldout_nb, evaluate

    def rows(filename):
        path = project / "results" / filename
        return {r["name"]: r for r in json.loads(path.read_text(encoding="utf-8"))}

    cv = rows("cv_results.json")
    saved = rows("heldout_results.json")
    train, _ = read_tweets(TRAIN_PATH)
    dev, _ = read_tweets(DEV_PATH)
    texts = {tweet.text for tweet in train}
    keep = np.array([tweet.text not in texts for tweet in dev])
    gold = np.array([tweet.label for tweet in dev])
    init_worker()
    predictions = []
    summary = {"original_n": len(dev), "excluded_n": int((~keep).sum()),
               "remaining_n": int(keep.sum()), "confusion_label_order": LABELS}
    for name in ("baseline_unigram", "combined_best"):
        config = cv[name]
        metrics, _, _, pred = heldout_nb(
            get_docs("train", config["prep"]), get_docs("dev", config["prep"]),
            config["spec"], _STATE["res"])
        if metrics["confusion"] != saved[name]["confusion"]:
            raise ValueError(f"{name} retrain differs from the saved dev matrix.")
        pred = np.array(pred)
        predictions.append(pred)
        clean = evaluate(gold[keep].tolist(), pred[keep].tolist())
        summary[name] = {"original_macro_f1": metrics["macro_f1"],
                         "original_confusion": metrics["confusion"],
                         "filtered_macro_f1": clean["macro_f1"]}
    first, second = predictions
    summary["baseline_only_correct"] = int(((first == gold) & (second != gold)).sum())
    summary["selected_only_correct"] = int(((first != gold) & (second == gold)).sum())
    summary["filtered_gain_95pct_interval_fixed_models"] = paired_bootstrap(
        gold[keep], first[keep], second[keep], LABELS)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd())
