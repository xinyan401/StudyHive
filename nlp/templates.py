"""
Question-template detection.

Builds on the A1 finding that a small set of openings
("what is the best way to", "how do i", "what are some")
starts a large share of questions. These openings carry
the *form* of a question, not its topic. Removing them
lets the duplicate detector compare what is actually
being asked.
"""

from collections import Counter

from .text import words, norm, STOPWORDS

TEMPLATE_WORDS = STOPWORDS | {
    "difference", "differences", "between", "tips", "advice", "reasons",
    "examples", "pros", "cons", "easiest", "fastest", "quickest", "simplest",
    "top", "important", "meaning", "recommend", "recommended", "suggest",
    "really", "actually", "like", "need", "want", "know", "start", "really",
    "please", "explain", "describe", "tell", "find", "great", "better",
    "worst", "main", "different", "types", "kinds", "kind", "type",
}


class TemplateStripper:
    """Learns frequent question openings and strips them."""

    def __init__(self, max_len=6, min_count=40):
        self.max_len = max_len
        self.min_count = min_count
        self.templates = {}      # tuple(opening) -> count

    def fit(self, questions):
        counts = Counter()
        for q in questions:
            w = words(q)
            for n in range(2, self.max_len + 1):
                if len(w) > n:
                    counts[tuple(w[:n])] += 1
        self.templates = {
            t: c for t, c in counts.items()
            if c >= self.min_count and all(x in TEMPLATE_WORDS for x in t)
        }
        return self

    def split(self, question):
        """Return (template_text, core_words)."""
        w = words(question)
        for n in range(min(self.max_len, len(w) - 1), 1, -1):
            if tuple(w[:n]) in self.templates:
                return " ".join(w[:n]), w[n:]
        return "", w

    def core(self, question):
        _, rest = self.split(question)
        return [norm(x) for x in rest if x not in STOPWORDS]

    def top(self, k=15):
        return sorted(self.templates.items(), key=lambda x: -x[1])[:k]
