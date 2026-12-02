"""
Text utilities shared by every NLP component.
"""

import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "doing", "have", "has", "had", "i", "me", "my", "we",
    "our", "you", "your", "he", "she", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "of", "in", "on", "at", "to", "for",
    "from", "by", "with", "about", "as", "into", "and", "or", "but", "if",
    "so", "than", "then", "there", "here", "can", "could", "should", "would",
    "will", "shall", "may", "might", "must", "what", "which", "who", "whom",
    "whose", "when", "where", "why", "how", "any", "some", "all", "very",
    "just", "also", "get", "one", "ones", "s", "t", "much", "many", "more",
    "most", "best", "good", "way", "ways", "anyone", "someone", "people",
    "possible", "it's", "i'm", "what's", "there's", "re", "ve", "ll", "d",
}

NEGATIONS = {"not", "no", "never", "without", "cannot", "can't", "don't",
             "doesn't", "isn't", "aren't", "won't", "didn't", "shouldn't"}

INTENTS = {
    "what": "what", "which": "which", "who": "who", "whom": "who",
    "when": "when", "where": "where", "why": "why", "how": "how",
    "is": "yesno", "are": "yesno", "can": "yesno", "could": "yesno",
    "should": "yesno", "would": "yesno", "do": "yesno", "does": "yesno",
    "did": "yesno", "will": "yesno", "was": "yesno", "were": "yesno",
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[?.!,;]")
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
PROPER_RE = re.compile(r"\b[A-Z][a-zA-Z0-9+#.]*\b")


def clean(text):
    """Lowercase, drop URLs and odd characters, squeeze spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.replace("’", "'")
    text = re.sub(r"[^a-z0-9\s'?.!,;+#]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokens(text):
    """Word and punctuation tokens (same scheme as the A1 model)."""
    return TOKEN_RE.findall(clean(text))


def words(text):
    """Word tokens only."""
    return WORD_RE.findall(clean(text))


def norm(w):
    """Light plural normalisation: jobs -> job, universities -> university."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def content_words(text):
    """Words that carry the topic of the question (plurals normalised)."""
    return [norm(w) for w in words(text) if w not in STOPWORDS]


def intent(text):
    """Coarse question type from the first question word."""
    for w in words(text)[:3]:
        if w in INTENTS:
            return INTENTS[w]
    return "other"


def numbers(text):
    return set(NUMBER_RE.findall(text or ""))


def proper_terms(text):
    """
    Capitalised terms that are not sentence-initial,
    e.g. 'Python', 'Java', 'MIT'. A mismatch here
    is a strong sign that two questions differ.
    """
    if not isinstance(text, str):
        return set()
    found = set()
    for sentence in re.split(r"[?.!]\s+", text):
        parts = PROPER_RE.findall(sentence)
        first = sentence.strip().split(" ")[0] if sentence.strip() else ""
        for p in parts:
            if p == first or p in ("I", "I'm"):
                continue
            found.add(p.lower())
    return found


def has_negation(text):
    return any(w in NEGATIONS for w in words(text))
