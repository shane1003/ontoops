"""Text normalization shared by the experiments (E2 rules): NFKC, lower case, punctuation removed,
whitespace collapsed; a light suffix fold; loose keys for spelling-only differences."""

import re
import unicodedata

PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
SPACE = re.compile(r"\s+")
PAREN = re.compile(r"\s*\([^)]*\)")
ARTICLES = {"a", "an", "the"}


def norm(text: str | None) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return SPACE.sub(" ", PUNCT.sub(" ", text)).strip()


def fold(word: str) -> str:
    """Light, deterministic suffix folding (no dictionary)."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if len(word) > 4 and re.search(r"(s|x|z|ch|sh)es$", word):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    return word


def loose_keys(text: str) -> set[str]:
    words = [fold(w) for w in norm(PAREN.sub("", text or "")).split() if w not in ARTICLES]
    if not words:
        return set()
    return {"seq:" + "".join(words), "bag:" + " ".join(sorted(words))}
