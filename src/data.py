"""Step 1 - read the SemEval 2014 Task B tweets and apply the text-processing pipeline.

Each tweet becomes a Doc holding:
    words       - the processed, lower-cased tokens used for word features
    raw_tokens  - the cased TweetTokenizer tokens (needed for all-caps, emoticons, POS tags)
    text        - the tweet text after HTML entities are decoded (needed for VADER)
    label       - 'pos', 'neg' or 'neu'
"""
import html
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

from nltk.tokenize import TweetTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, 'data')
TRAIN_PATH = os.path.join(DATA_DIR, 'semeval', 'downloaded-tweeti-b-dist.tsv')
DEV_PATH = os.path.join(DATA_DIR, 'semeval', 'downloaded-tweeti-b.dev.dist.tsv')
STOPWORDS_PATH = os.path.join(DATA_DIR, 'stopwords_twitter.txt')

# Same collapsing as the course template classifySemevalTweets.py:
# objective, neutral and objective-OR-neutral all become 'neu'.
LABEL_MAP = {
    '"positive"': 'pos',
    '"negative"': 'neg',
    '"neutral"': 'neu',
    '"objective"': 'neu',
    '"objective-OR-neutral"': 'neu',
}
LABELS = ['pos', 'neg', 'neu']

# Negation words. LAB_NEGATION is the list used in the course negation lab.
# TWITTER_NEGATION adds the apostrophe-less spellings that are common in tweets
# ("dont", "cant") - TweetTokenizer keeps "don't" as one token, so those are caught by
# the n't suffix test, but "dont" would otherwise be missed.
LAB_NEGATION = {'no', 'not', 'never', 'none', 'nowhere', 'nothing', 'noone', 'rather',
                'hardly', 'scarcely', 'rarely', 'seldom', 'neither', 'nor'}
TWITTER_NEGATION = LAB_NEGATION | {
    'cannot', 'cant', 'dont', 'doesnt', 'didnt', 'wont', 'wouldnt', 'shouldnt', 'couldnt',
    'isnt', 'arent', 'wasnt', 'werent', 'aint', 'havent', 'hasnt', 'hadnt', 'nobody',
    'without', 'nah', 'nope'}

URL_RE = re.compile(r'^(https?://|www\.)', re.IGNORECASE)
ELONGATED_RE = re.compile(r'(\w)\1{2,}')      # a letter repeated 3+ times: "sooo"
PUNCT_RE = re.compile(r'^[^\w\s]+$')           # tokens made only of punctuation (also emoticons)


@dataclass
class Tweet:
    tweet_id: str
    text: str
    label: str
    tokens: list
    raw_label: str = ''


@dataclass
class Doc:
    words: list
    raw_tokens: list
    text: str
    label: str
    tweet_id: str = ''
    pos_tags: list = field(default=None, repr=False)


def is_negation(word, negation_words):
    """A token negates if it is in the list or ends in n't (TweetTokenizer keeps "don't" whole)."""
    return word in negation_words or word.endswith("n't")


def read_tweets(path):
    """Read one SemEval tsv file. Returns (tweets, counts). 'Not Available' tweets are dropped."""
    tokenizer = TweetTokenizer(preserve_case=True)
    tweets, counts = [], {'rows': 0, 'not_available': 0, 'duplicate_ids': 0}
    seen = set()
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 4:
                continue
            counts['rows'] += 1
            tweet_id, label, text = parts[0], parts[2], '\t'.join(parts[3:])
            if text == 'Not Available':
                counts['not_available'] += 1
                continue
            if tweet_id in seen:
                counts['duplicate_ids'] += 1
                continue
            seen.add(tweet_id)
            text = html.unescape(text)          # &amp; -> &, &lt;3 -> <3
            tweets.append(Tweet(tweet_id, text, LABEL_MAP[label], tokenizer.tokenize(text),
                                raw_label=label.strip('"')))
    return tweets, counts


@lru_cache(maxsize=None)
def read_stopwords(keep_negation=False):
    with open(STOPWORDS_PATH, encoding='utf-8') as f:
        words = {line.strip() for line in f if line.strip()}
    if keep_negation:
        words = {w for w in words if not is_negation(w, TWITTER_NEGATION)}
    return words


def normalize_token(token):
    """Twitter normalisation: URLs and @users to placeholders, drop '#', shorten elongations."""
    token = token.replace('’', "'")
    if URL_RE.match(token):
        return '<url>'
    if token.startswith('@') and len(token) > 1:
        return '<user>'
    token = token.lower()
    if token.startswith('#') and len(token) > 1:
        token = token[1:]
    return ELONGATED_RE.sub(r'\1\1', token)    # "sooooo" -> "soo", "goooood" -> "good"


# Pre-processing configurations compared in experiment group A.
PREPROCESSING = {
    'lower': dict(normalize=False, stopwords=None, remove_punct=False),
    'normalized': dict(normalize=True, stopwords=None, remove_punct=False),
    'normalized_stop': dict(normalize=True, stopwords='all', remove_punct=False),
    'normalized_stop_keepneg': dict(normalize=True, stopwords='keep_negation', remove_punct=False),
    'normalized_nopunct': dict(normalize=True, stopwords=None, remove_punct=True),
}


def preprocess(tokens, normalize=True, stopwords=None, remove_punct=False):
    if normalize:
        words = [normalize_token(t) for t in tokens]
    else:
        words = [t.lower() for t in tokens]
    if remove_punct:
        words = [w for w in words if not PUNCT_RE.match(w)]
    if stopwords:
        stop = read_stopwords(keep_negation=(stopwords == 'keep_negation'))
        words = [w for w in words if w not in stop]
    return words


def build_docs(tweets, preprocessing='normalized', pos_tags=None):
    config = PREPROCESSING[preprocessing]
    docs = []
    for i, t in enumerate(tweets):
        docs.append(Doc(words=preprocess(t.tokens, **config), raw_tokens=t.tokens, text=t.text,
                        label=t.label, tweet_id=t.tweet_id,
                        pos_tags=pos_tags[i] if pos_tags is not None else None))
    return docs
