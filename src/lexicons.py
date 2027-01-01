"""Sentiment lexicons used by the feature functions.

Subjectivity (Wilson, Wiebe & Hoffmann 2005) and LIWC 2007 come from the course files.
The Bing Liu opinion lexicon and VADER are the additional lexicons (advanced task); both
ship with NLTK and are read from the project's local nltk_data folder.
"""
import os

import nltk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEX_DIR = os.path.join(ROOT, 'data', 'lexicons')
nltk.data.path.insert(0, os.path.join(ROOT, 'nltk_data'))

SUBJECTIVITY_PATH = os.path.join(LEX_DIR, 'subjclueslen1-HLTEMNLP05.tff')
LIWC_PATH = os.path.join(LEX_DIR, 'liwcdic2007.dic')

# LIWC 2007 category numbers (from liwccat2007.txt) used as features.
LIWC_CATEGORIES = {'posemo': '126', 'negemo': '127', 'anx': '128', 'anger': '129',
                   'sad': '130', 'swear': '22', 'negate': '19', 'assent': '462'}


def read_subjectivity(path=SUBJECTIVITY_PATH):
    """word -> (strength, polarity), parsed like the course's readSubjectivity().

    Lines are key=value pairs, e.g.
    type=weaksubj len=1 word1=abandoned pos1=adj stemmed1=n priorpolarity=negative
    As in the course reader, the POS tag is ignored and the last entry for a word wins.
    """
    lexicon = {}
    with open(path, encoding='latin-1') as f:
        for line in f:
            fields = dict(item.split('=', 1) for item in line.split() if '=' in item)
            if 'word1' in fields and 'priorpolarity' in fields:
                lexicon[fields['word1']] = (fields['type'], fields['priorpolarity'])
    return lexicon


class LIWC:
    """LIWC dictionary with the stem* prefix matching used by the course's isPresent()."""

    def __init__(self, path=LIWC_PATH):
        wanted = set(LIWC_CATEGORIES.values())
        self.exact, self.stems = {}, {}
        with open(path, encoding='latin-1') as f:
            for line in f:
                items = line.split()
                if len(items) < 2 or items[0].startswith('%'):
                    continue
                cats = {c for c in items[1:] if c in wanted}
                if not cats:
                    continue
                word = items[0].lower()
                target = self.stems if word.endswith('*') else self.exact
                key = word.rstrip('*')
                target.setdefault(key, set()).update(cats)
        self.max_stem = max(len(s) for s in self.stems)
        self._cache = {}

    def categories(self, word):
        """Set of LIWC category numbers (as strings) that the word belongs to."""
        if word in self._cache:
            return self._cache[word]
        cats = set(self.exact.get(word, ()))
        for k in range(1, min(len(word), self.max_stem) + 1):
            cats |= self.stems.get(word[:k], set())
        self._cache[word] = cats
        return cats


def read_opinion_lexicon():
    from nltk.corpus import opinion_lexicon
    return set(opinion_lexicon.positive()), set(opinion_lexicon.negative())


def load_vader():
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


class Resources:
    """All lexicons, loaded once per process."""

    def __init__(self):
        self.subjectivity = read_subjectivity()
        self.liwc = LIWC()
        self.bing_pos, self.bing_neg = read_opinion_lexicon()
        self.vader = load_vader()
