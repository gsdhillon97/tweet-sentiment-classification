"""Step 2 - feature functions in NLTK notation (each returns a dict of feature name -> value).

Vocabulary-based features (unigrams, negation, bigrams) are fitted on the TRAINING portion
only (inside each cross-validation fold, and on the full training set for the held-out test),
so no information from the test tweets leaks into the feature definitions.

Lab features (shown in class): unigram BOW, NOT_ next-word negation, chi-square bigrams,
POS tag counts, Subjectivity lexicon counts.
New features (not shown in class): negation scope to punctuation with a Twitter negation
list, LIWC emotion categories, Twitter style features, and a negation-aware vote across
three lexicons. Additional lexicons (advanced task): Bing Liu opinion lexicon and VADER.
"""
import re

import nltk

from .data import LAB_NEGATION, TWITTER_NEGATION, is_negation
from .lexicons import LIWC_CATEGORIES

COUNT_CAP = 3          # NLTK NB treats each count as its own value, so large rare counts are capped
POS_CAP = 6


def cap(n, limit=COUNT_CAP):
    return n if n < limit else limit


# ---------------------------------------------------------------- vocabularies (fit on train)

def get_word_features(docs, n):
    """The n most frequent words in the training docs (the course BOW recipe)."""
    all_words = nltk.FreqDist(w for d in docs for w in d.words)
    return [w for (w, _) in all_words.most_common(n)]


def _is_punct(w):
    return re.fullmatch(r'[^\w\s<>]+', w) is not None


def get_bigram_features(docs, k, method='chi_sq', min_freq=3):
    """Top k bigrams from the training docs. 'chi_sq' = the lab's collocation ranking,
    'freq' = the k most frequent bigrams. Bigrams are counted within tweets, never across them."""
    if method == 'freq':
        counts = nltk.FreqDist(bg for d in docs for bg in nltk.bigrams(d.words)
                               if not (_is_punct(bg[0]) and _is_punct(bg[1])))
        return [bg for (bg, _) in counts.most_common(k)]
    finder = nltk.collocations.BigramCollocationFinder.from_documents([d.words for d in docs])
    finder.apply_freq_filter(min_freq)
    finder.apply_ngram_filter(lambda w1, w2: _is_punct(w1) and _is_punct(w2))
    return finder.nbest(nltk.collocations.BigramAssocMeasures.chi_sq, k)


# ---------------------------------------------------------------- negation scope

SCOPE_END_RE = re.compile(r'^[.,!?;:]+$')
SCOPE_END_WORDS = {'but', '<url>'}


def negation_marks(words, negation_words, scope, window=None):
    """True for each word that falls inside a negation scope.
    scope='next'  : only the word right after a negation word (the lab version)
    scope='punct' : every word up to the next punctuation mark, 'but' or a URL (new);
                    window=k additionally stops the scope after k words"""
    marks = [False] * len(words)
    i, n = 0, len(words)
    while i < n:
        if is_negation(words[i], negation_words):
            if scope == 'next':
                if i + 1 < n:
                    marks[i + 1] = True
                i += 2
                continue
            j = i + 1
            while j < n and not (SCOPE_END_RE.match(words[j]) or words[j] in SCOPE_END_WORDS):
                if window is not None and j - i > window:
                    break
                marks[j] = True
                j += 1
            i = j
            continue
        i += 1
    return marks


# ---------------------------------------------------------------- word feature functions

class WordFeatures:
    """Unigram BOW features V_word, optionally with NOT handling (V_NOTword)."""

    def __init__(self, word_features, negation=None):
        self.word_set = set(word_features)
        self.v_name = {w: 'V_' + w for w in word_features}
        self.negation = negation
        names = list(self.v_name.values())
        if negation:
            self.not_name = {w: 'V_NOT' + w for w in word_features}
            names += list(self.not_name.values())
            self.negation_words = LAB_NEGATION if negation['words'] == 'lab' else TWITTER_NEGATION
        self.names = names

    def __call__(self, doc):
        features = dict.fromkeys(self.names, False)
        if not self.negation:
            for w in self.word_set.intersection(doc.words):
                features[self.v_name[w]] = True
            return features
        marks = negation_marks(doc.words, self.negation_words, self.negation['scope'],
                               self.negation.get('window'))
        for w, negated in zip(doc.words, marks):
            if w in self.word_set:
                features[(self.not_name if negated else self.v_name)[w]] = True
        return features


class BigramFeatures:
    def __init__(self, bigram_features):
        self.bigrams = bigram_features
        self.names = {bg: 'B_{}_{}'.format(*bg) for bg in bigram_features}

    def __call__(self, doc):
        present = set(nltk.bigrams(doc.words))   # a set: a bare nltk.bigrams generator is used up by `in`
        return {self.names[bg]: (bg in present) for bg in self.bigrams}


# ---------------------------------------------------------------- doc-only feature functions

def pos_features(doc):
    """Lab POS feature: counts of nouns, verbs, adjectives, adverbs (tags from the cased tokens)."""
    counts = {'nouns': 0, 'verbs': 0, 'adjectives': 0, 'adverbs': 0}
    for _, tag in doc.pos_tags:
        if tag.startswith('N'):
            counts['nouns'] += 1
        elif tag.startswith('V'):
            counts['verbs'] += 1
        elif tag.startswith('J'):
            counts['adjectives'] += 1
        elif tag.startswith('R'):
            counts['adverbs'] += 1
    return {k: cap(v, POS_CAP) for k, v in counts.items()}


def subjectivity_features(doc, SL):
    """Lab Subjectivity feature: weak words count 1, strong words count 2."""
    weak_pos = strong_pos = weak_neg = strong_neg = 0
    for w in doc.words:
        if w in SL:
            strength, polarity = SL[w]
            if polarity == 'positive':
                if strength == 'weaksubj':
                    weak_pos += 1
                else:
                    strong_pos += 1
            elif polarity == 'negative':
                if strength == 'weaksubj':
                    weak_neg += 1
                else:
                    strong_neg += 1
    return {'positivecount': cap(weak_pos + 2 * strong_pos, 5),
            'negativecount': cap(weak_neg + 2 * strong_neg, 5)}


def liwc_features(doc, liwc):
    """NEW: counts of words in 8 LIWC categories (emotion, anger, sadness, swearing, assent...)."""
    counts = dict.fromkeys(LIWC_CATEGORIES, 0)
    for w in doc.words:
        cats = liwc.categories(w)
        if cats:
            for name, number in LIWC_CATEGORIES.items():
                if number in cats:
                    counts[name] += 1
    return {'LIWC_' + k: cap(v) for k, v in counts.items()}


def opinion_features(doc, bing_pos, bing_neg):
    """Additional lexicon: Bing Liu opinion lexicon (6,789 words, includes misspellings)."""
    return {'bing_pos': cap(sum(w in bing_pos for w in doc.words)),
            'bing_neg': cap(sum(w in bing_neg for w in doc.words))}


def vader_features(doc, vader):
    """Additional lexicon: VADER compound score (valence lexicon + rules tuned on social media),
    binned into 5 values: strong neg, neg, neutral, pos, strong pos."""
    c = vader.polarity_scores(doc.text)['compound']
    if c <= -0.5:
        b = 0
    elif c <= -0.05:
        b = 1
    elif c < 0.05:
        b = 2
    elif c < 0.5:
        b = 3
    else:
        b = 4
    return {'vader_bin': b}


POS_EMOTICON_RE = re.compile(r"""^(?:
      [:;=8][\-o\*']?[\)\]\}dDpP3>]+      # :)  ;-)  =D  :P  :3
    | [\(\[\{<][\-o\*']?[:;=8]            # (:  (-:
    | <3+                                 # <3
    | \^[_\-\.]?\^                        # ^_^
    | [xX][dD]+                           # xD
    )$""", re.VERBOSE)
NEG_EMOTICON_RE = re.compile(r"""^(?:
      [:;=8][\-o\*']?[\(\[\{/\\@]+        # :(  :-(  :/  :\  :@
    | [\)\]\}][\-o\*']?[:;=8]             # ):
    | D[\-o\*']?[:;=8X]                   # D:  DX
    | :'\(+                               # :'(
    | </3                                 # broken heart
    | -_+-                                # -_-
    | >[:;]\(                             # >:(
    )$""", re.VERBOSE)
POS_EMOJI = set('\U0001F600\U0001F601\U0001F602\U0001F603\U0001F604\U0001F605\U0001F606'
                '\U0001F60A\U0001F60D\U0001F618\U0001F609\U0001F642\U0001F60E\U0001F44D'
                '❤♥\U0001F495\U0001F496\U0001F497\U0001F499\U0001F49A\U0001F49B'
                '\U0001F49C✌\U0001F389\U0001F60B☺')
NEG_EMOJI = set('\U0001F61E\U0001F622\U0001F62D\U0001F620\U0001F621\U0001F494\U0001F44E'
                '\U0001F641\U0001F612\U0001F629\U0001F62B\U0001F624\U0001F623\U0001F616'
                '\U0001F614\U0001F615\U0001F61F\U0001F625\U0001F630\U0001F631☹')
ELONGATED_LETTERS_RE = re.compile(r'([a-zA-Z])\1{2,}')


def twitter_style_features(doc):
    """NEW: informal-text cues - emoticons/emoji, elongated words, ALL-CAPS words,
    ! and ? counts, hashtags, links and @mentions."""
    emo_pos = emo_neg = elongated = caps = hashtags = 0
    has_url = has_mention = False
    for t in doc.raw_tokens:
        if POS_EMOTICON_RE.match(t) or any(ch in POS_EMOJI for ch in t):
            emo_pos += 1
            continue
        if NEG_EMOTICON_RE.match(t) or any(ch in NEG_EMOJI for ch in t):
            emo_neg += 1
            continue
        if t.startswith('#') and len(t) > 1:
            hashtags += 1
        elif t.startswith('@') and len(t) > 1:
            has_mention = True
        elif t.lower().startswith(('http://', 'https://', 'www.')):
            has_url = True
        if ELONGATED_LETTERS_RE.search(t):
            elongated += 1
        if len(t) >= 2 and t.isalpha() and t.isupper():
            caps += 1
    return {'emo_pos': cap(emo_pos, 2), 'emo_neg': cap(emo_neg, 2),
            'elongated': cap(elongated, 2), 'allcaps': cap(caps),
            'exclaim': cap(doc.text.count('!')), 'question': cap(doc.text.count('?'), 2),
            'hashtags': cap(hashtags, 2), 'has_url': has_url, 'has_mention': has_mention}


def lexicon_vote_features(doc, res):
    """NEW: negation-aware vote across Subjectivity, LIWC and Bing Liu.
    Each word scores +/-1 per lexicon that lists it (+/-2 for strong subjectivity); a word
    inside a negation scope (up to 3 words, stopping at punctuation) has its score flipped,
    so "not good" counts as negative evidence rather than positive."""
    marks = negation_marks(doc.words, TWITTER_NEGATION, 'punct', window=3)
    pos_score = neg_score = flipped = 0
    for w, negated in zip(doc.words, marks):
        s = 0
        if w in res.subjectivity:
            strength, polarity = res.subjectivity[w]
            weight = 2 if strength == 'strongsubj' else 1
            s += weight if polarity == 'positive' else -weight if polarity == 'negative' else 0
        cats = res.liwc.categories(w)
        s += ('126' in cats) - ('127' in cats)
        s += (w in res.bing_pos) - (w in res.bing_neg)
        if s and negated:
            s, flipped = -s, flipped + 1
        if s > 0:
            pos_score += s
        elif s < 0:
            neg_score -= s
    net = pos_score - neg_score
    return {'lex_pos': cap((pos_score + 1) // 2, 3), 'lex_neg': cap((neg_score + 1) // 2, 3),
            'lex_net': 1 + (net > 1) - (net < -1),      # 0 = negative, 1 = mixed/none, 2 = positive
            'lex_flipped': flipped > 0}


STATIC_GROUPS = ('pos', 'subjectivity', 'liwc', 'opinion', 'vader', 'twitter', 'lexvote')


def static_features(doc, groups, res):
    features = {}
    for g in groups:
        if g == 'pos':
            features.update(pos_features(doc))
        elif g == 'subjectivity':
            features.update(subjectivity_features(doc, res.subjectivity))
        elif g == 'liwc':
            features.update(liwc_features(doc, res.liwc))
        elif g == 'opinion':
            features.update(opinion_features(doc, res.bing_pos, res.bing_neg))
        elif g == 'vader':
            features.update(vader_features(doc, res.vader))
        elif g == 'twitter':
            features.update(twitter_style_features(doc))
        elif g == 'lexvote':
            features.update(lexicon_vote_features(doc, res))
        else:
            raise ValueError(g)
    return features


# ---------------------------------------------------------------- one feature set = one spec

class Featurizer:
    """Turns a feature-set spec into an NLTK feature function.

    spec keys: vocab (int), negation (None or {'words': 'lab'|'twitter', 'scope': 'next'|'punct'}),
               bigrams (0 or int), bigram_method ('chi_sq'|'freq'), static (list of STATIC_GROUPS)
    fit(train_docs) chooses the vocabularies from the training docs only.
    """

    def __init__(self, spec, res):
        self.spec, self.res = spec, res
        self.static_groups = list(spec.get('static', []))
        self._static_cache = {}

    def fit(self, train_docs):
        self.word_features = get_word_features(train_docs, self.spec['vocab'])
        self.words = WordFeatures(self.word_features, self.spec.get('negation'))
        k = self.spec.get('bigrams', 0)
        self.bigram_features = (get_bigram_features(train_docs, k, self.spec.get('bigram_method', 'chi_sq'))
                                if k else [])
        self.bigrams = BigramFeatures(self.bigram_features) if k else None
        return self

    def static(self, doc):
        key = doc.tweet_id
        if key not in self._static_cache:
            self._static_cache[key] = static_features(doc, self.static_groups, self.res)
        return self._static_cache[key]

    def __call__(self, doc):
        features = self.words(doc)
        if self.bigrams:
            features.update(self.bigrams(doc))
        if self.static_groups:
            features.update(self.static(doc))
        return features
