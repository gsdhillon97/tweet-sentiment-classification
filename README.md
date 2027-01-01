# Tweet Sentiment Classification

**Gary Dhillon · IST 664 Natural Language Processing Final Project**

Which hand-built features actually help a classifier tell positive, negative and neutral tweets apart? This project answers that on the SemEval-2014 Task 9B Twitter corpus. It compares thirteen feature additions against a tuned bag-of-words baseline using NLTK Naive Bayes, seeded stratified five-fold cross-validation and a separate held-out dev set. It then benchmarks the selected feature set against five scikit-learn classifiers.

[Read the full report (PDF)](report/Dhillon_Gurdip_IST_664_Final_Project_Report.pdf)

## Headline results

| Metric | Unigram baseline | Selected feature set | Change |
| --- | ---: | ---: | ---: |
| Cross-validated macro-F1 (8,178 training tweets) | 0.616 | **0.697** | +8.1 pts |
| Held-out macro-F1 (1,409 dev tweets) | 0.598 | **0.665** | +6.7 pts |
| Held-out negative recall | 0.516 | **0.699** | +18.3 pts |
| Held-out F1-PN (SemEval metric) | 0.566 | **0.655** | +8.9 pts |
| Held-out errors | 541 | **464** | −77 |

- McNemar's exact test on the dev set shows a significant difference in overall error rate (p ≈ 0.00001).
- A paired bootstrap (10,000 resamples, seed 42) puts the 95% interval for the dev macro-F1 gain at 0.042 to 0.093, after excluding the 8 dev texts that also appear in training.
- Lexicon features gave the largest individual gains (+2.1 to +5.2 macro-F1 points). A three-word negation window beat the longer and shorter scopes.

## Project overview

| Component | Scope |
| --- | --- |
| Task | Three-way message polarity: positive, negative, neutral |
| Data | SemEval-2014 Task 9, subtask B. 8,178 training and 1,409 dev tweets after removing unavailable and duplicate rows |
| Class balance (train) | 37.3% positive, 14.7% negative, 48.0% neutral |
| Primary model | NLTK `NaiveBayesClassifier` on feature dictionaries |
| Evaluation | Seeded (42) stratified 5-fold CV for selection; one held-out dev evaluation; McNemar's test; paired bootstrap |
| Selection metric | Macro-F1 (weights the small negative class equally) |
| Comparison models | scikit-learn Multinomial NB, Bernoulli NB, logistic regression (plain and class-balanced), linear SVM |
| Environment | Python 3.14; NLTK 3.10, scikit-learn 1.9 (pinned in `requirements.txt`) |

**Business framing.** A social media team could use negative-sentiment predictions to flag possible customer complaints for review. That makes negative recall, not accuracy, the measure that matters most: a model that labels everything neutral already scores 48% accuracy.

## Method

1. **Text processing.** Decode HTML entities, tokenize with NLTK's `TweetTokenizer` (keeps emoticons, @mentions, hashtags, URLs and contractions whole) and compare five pre-processing pipelines: lower-case only, Twitter normalization, stop-word removal (with and without negation words) and punctuation removal.
2. **Feature engineering.** Starting from a tuned 2,000-word unigram baseline, add each feature family alone:
   - Negation in four versions, varying the negation-word list (course lab list vs. a Twitter list with spellings like "dont") and the scope (next word, to punctuation, three-word window)
   - Bigrams selected by chi-square or by frequency
   - POS tag counts
   - Lexicons: MPQA Subjectivity, LIWC 2007 categories, Bing Liu opinion lexicon and a binned VADER compound score
   - Twitter style cues: emoticons and emoji, elongated words, ALL-CAPS, "!" and "?", hashtags, links and mentions
   - A new negation-aware lexicon vote that combines Subjectivity, LIWC and Bing Liu and flips polarity inside a negation window
3. **Combination, ablation and selection.** Combine every component, measure each one's contribution by removing it, then run greedy backward elimination until no single removal improves CV macro-F1.
4. **Held-out test and classifier comparison.** Retrain every configuration on all training tweets, test once on the dev set, and run the scikit-learn classifiers on the same features and folds.

Vocabularies are fitted inside each training fold, so validation text never chooses the features it is scored on.

## Results

### Pre-processing and vocabulary size

![Cross-validated macro-F1 for five pre-processing pipelines and five vocabulary sizes](assets/fig1-preprocessing-vocab.png)

The simple lower-case pipeline with a 2,000-word vocabulary was kept. Normalization changed nothing at three decimals, and removing punctuation cost 2 points because emoticons and "!" carry sentiment.

### Each feature family added alone

![Change in macro-F1 over the unigram baseline for each feature family](assets/fig2-single-features.png)

All five lexicon additions won on all five folds. The negation-aware lexicon vote raised negative F1 from 0.456 to 0.552. Bigrams hurt when added alone.

### Ablation from the full combination

![Change in macro-F1 when each component is removed from the all-features model](assets/fig3-ablation.png)

The full combination scored 0.691. Removing negation or Twitter style cues hurt most. Removing the separate Subjectivity counts *improved* the score to 0.697, because their signal overlaps with the lexicon vote. Greedy elimination stopped after that one removal. The selected model uses 4,528 features: three-word-window negation over 2,000 words, 500 frequent bigrams, POS counts, LIWC, Bing Liu, VADER, Twitter style cues and the lexicon vote.

### Classifier comparison

| Features | Classifier | CV macro-F1 | Held-out macro-F1 | Held-out neg recall |
| --- | --- | ---: | ---: | ---: |
| Selected set | **NLTK Naive Bayes** | **0.697** | **0.665** | **0.699** |
| Selected set | Multinomial NB | 0.688 | 0.664 | 0.675 |
| Selected set | Bernoulli NB | 0.685 | 0.662 | 0.671 |
| Selected set | Logistic regression, balanced | 0.670 | 0.656 | 0.633 |
| Selected set | Logistic regression | 0.671 | 0.650 | 0.529 |
| Selected set | Linear SVM | 0.635 | 0.628 | 0.484 |
| Baseline | NLTK Naive Bayes | 0.616 | 0.598 | 0.516 |

On these features, the feature engineering moved NLTK Naive Bayes by 6.7 dev points, while the six classifiers spanned only 3.7 points. The scikit-learn models ran with default settings and no tuning, so this is not a general ranking of classifiers.

## Repository structure

```text
.
├── README.md
├── requirements.txt          pinned package versions used for the verified run
├── run_all.py                runs every experiment stage and writes results/
├── verify_dev_results.py     retrains baseline and selected model, checks dev results, bootstrap CI
├── src/
│   ├── data.py               reading the TSVs, label merging, tokenization, pre-processing pipelines
│   ├── features.py           every feature function, in NLTK feature-dictionary form
│   ├── lexicons.py           Subjectivity, LIWC, Bing Liu and VADER readers
│   ├── evaluation.py         stratified folds, precision/recall/F1, confusion matrices
│   ├── experiments.py        feature-set specs and the parallel job runner
│   └── sklearn_models.py     scikit-learn classifiers on the same features (own sparse conversion)
├── data/
│   └── stopwords_twitter.txt 156-word stop list used by the stop-word pipelines
├── report/
│   └── Dhillon_Gurdip_IST_664_Final_Project_Report.pdf
└── assets/                   figures from the report
```

## Data and reproduction

**The tweet data is not included.** The assignment prohibits public distribution of the course Twitter data, and SemEval originally released only tweet IDs because of Twitter's terms. This repository therefore holds the code, the report, aggregate results and the stop-word list (`data/stopwords_twitter.txt`). The `.gitignore` keeps every other file under `data/`, plus `nltk_data/` and `results/`, out of version control.

To rerun the experiments you need authorized copies of these inputs, placed relative to `run_all.py`:

```text
data/semeval/downloaded-tweeti-b-dist.tsv        SemEval-2014 Task 9B training tweets
data/semeval/downloaded-tweeti-b.dev.dist.tsv    SemEval-2014 Task 9B dev tweets
data/lexicons/subjclueslen1-HLTEMNLP05.tff       MPQA Subjectivity lexicon
data/lexicons/liwcdic2007.dic                    LIWC 2007 dictionary (licensed; not redistributable)
```

Each TSV row has four tab-separated fields: tweet ID, user ID, label (`"positive"`, `"negative"`, `"neutral"`, `"objective"` or `"objective-OR-neutral"`) and tweet text. Rows whose text is `Not Available` are skipped.

Then, from the repository root in an activated Python environment:

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader -d nltk_data averaged_perceptron_tagger_eng vader_lexicon opinion_lexicon
python -B -u run_all.py --workers 8
python -B verify_dev_results.py
```

- `run_all.py` runs all six stages (pre-processing, vocabulary size, single features, combinations, held-out test, classifier comparison). It took about 25 minutes on 16 cores. Use fewer workers on machines with limited memory.
- The first run POS-tags every tweet and caches the tags at `data/cache/pos_tags.json`.
- `run_all.py --tables-only` rebuilds `results/summary_tables.md` from saved JSON without rerunning anything.
- `verify_dev_results.py` retrains the baseline and selected models, checks them against the saved dev confusion matrices and prints the overlap-excluded results and bootstrap interval.

A full rerun in a clean project copy reproduced every saved metric and selection decision, excluding timings. Results may vary slightly in other environments, particularly for the linear SVM, whose random state is not set.

## Limitations

- **Dataset age and gaps.** The tweets date to 2014, and about 15% of training rows were no longer available when the corpus was downloaded. The missing tweets may differ systematically from those retained.
- **Label merging.** Objective and neutral labels are merged into one class, so factual announcements and neutral opinions share a label.
- **Selection optimism.** Configurations were chosen on the same CV folds that report their scores. The CV-to-dev drop for the selected model (3.2 points) was larger than for the baseline (1.8). Nested selection or a fresh test set would give a cleaner estimate.
- **Neutral/negative boundary.** The selected model makes 21 more neutral-to-negative errors on dev than the baseline, while cutting negative-to-other errors by 53.
- **Representation.** Capped counts, a news-trained POS tagger and a fixed negation window simplify the model. Sarcasm and implicit sentiment remain likely sources of error.

## Future work

- Nested cross-validation, or a new untouched test set, to evaluate the whole selection procedure.
- Tune regularization, scaling and feature encoding for the linear models inside the training folds before comparing classifiers again.
- A Twitter-trained POS tagger, broader emoji coverage and context-sensitive models, each tested against a stated hypothesis.
- Systematic annotation of error types to measure how common sarcasm and implicit sentiment really are.

## References

- Rosenthal, S., Ritter, A., Nakov, P. and Stoyanov, V. (2014). SemEval-2014 Task 9: Sentiment Analysis in Twitter. *Proceedings of SemEval 2014*.
- Wilson, T., Wiebe, J. and Hoffmann, P. (2005). Recognizing contextual polarity in phrase-level sentiment analysis. *Proceedings of HLT/EMNLP 2005*.
- Hu, M. and Liu, B. (2004). Mining and summarizing customer reviews. *Proceedings of KDD 2004*.
- Hutto, C. J. and Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *Proceedings of ICWSM 2014*.
- Pennebaker, J. W. et al. (2007). *The Development and Psychometric Properties of LIWC2007*.
- Bird, S., Klein, E. and Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12.
