"""Tagged lexicons + the weak-phrase replacement map.

Pure data + lookup helpers, no external deps, so this is offline/test-safe and shared
by every text-analysis module. Tags: ``filler | hedge | weasel | intensifier | weak``.

Context-sensitive words (``like, so, well, right, okay``) are NOT counted by raw
membership; callers use :func:`is_context_filler` with positional info to avoid
flagging legitimate content uses ("I feel *like* running", "*So*, the result is...").
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid a runtime import cycle; only needed for type hints
    from .schema import Transcript

# --------------------------------------------------------------------------- #
# Single-token lexicons
# --------------------------------------------------------------------------- #

# Non-lexical filled pauses: almost always fillers regardless of context.
FILLED_PAUSES: set[str] = {
    "um", "umm", "uh", "uhh", "uhm", "er", "err", "erm", "ah", "ahh",
    "hmm", "hm", "mm", "mmm", "mhm", "uh-huh", "huh",
}
_STRETCHED_UM = re.compile(r"u+[hm]+|h+m+|m{2,}|a+h+|e+r+m*")


def is_um(tok: str) -> bool:
    """Any spelling of um, uh, er, ah or hmm ("ummm"). ``FILLED_PAUSES`` alone feeds the older scores."""
    return tok in FILLED_PAUSES or bool(_STRETCHED_UM.fullmatch(tok))


def is_spelled_out(text: str) -> bool:
    """"HMM" or "MMM" in capitals is an acronym being read out, not a filled pause."""
    return re.fullmatch(r"\W*[HM]{3,}\W*", text) is not None and "[" not in text


# Discourse-marker fillers whose "filler-ness" depends on context.
CONTEXT_FILLERS: set[str] = {
    "like", "so", "well", "right", "okay", "ok", "anyway", "anyways", "see",
}

# Always-treated discourse fillers (low severity but counted).
DISCOURSE_FILLERS: set[str] = {
    "basically", "actually", "literally", "honestly",
}

HEDGES: set[str] = {
    "maybe", "perhaps", "possibly", "probably", "might", "could", "may",
    "seems", "seemingly", "apparently", "somewhat", "fairly", "quite",
    "rather", "arguably", "presumably", "supposedly", "allegedly",
    "essentially", "kinda", "sorta",
}

# Vague quantifiers / placeholder nouns.
WEASEL: set[str] = {
    "many", "some", "several", "various", "most", "few", "numerous",
    "stuff", "things", "thing", "something", "someone", "somewhere",
}

INTENSIFIERS: set[str] = {
    "very", "really", "extremely", "totally", "absolutely", "completely",
    "super", "definitely", "incredibly", "highly", "just", "simply",
    "truly", "surprisingly", "particularly", "utterly", "deeply",
}

# Wordy / weak single tokens (union members folded into WEAK below).
_WEAK_EXTRA: set[str] = {"utilize", "leverage", "synergy", "impactful", "nice", "good", "bad"}

WEAK: set[str] = HEDGES | WEASEL | INTENSIFIERS | _WEAK_EXTRA

# --------------------------------------------------------------------------- #
# Multi-word phrases (tagged). Matched by scanning normalized n-grams.
# --------------------------------------------------------------------------- #

PHRASE_TAGS: dict[str, set[str]] = {
    "you know": {"filler"},
    "i mean": {"filler"},
    "you see": {"filler"},
    "let me see": {"filler"},
    "let's see": {"filler"},
    "you know what i mean": {"filler"},
    "sort of": {"filler", "hedge"},
    "kind of": {"filler", "hedge"},
    "i think": {"hedge"},
    "i guess": {"hedge", "filler"},
    "i suppose": {"hedge"},
    "i believe": {"hedge"},
    "i feel like": {"hedge"},
    "a bit": {"hedge"},
    "a little": {"hedge"},
    "more or less": {"hedge"},
    "to some extent": {"hedge"},
    "a number of": {"weasel"},
    "a lot of": {"weasel"},
    "a couple of": {"weasel"},
    "in order to": {"weak"},
    "due to the fact that": {"weak"},
    "at this point in time": {"weak"},
    "for all intents and purposes": {"weak"},
}

# --------------------------------------------------------------------------- #
# Replacement suggestions: weak word/phrase -> stronger or "" (cut it).
# An empty string means "delete this word; it adds nothing."
# --------------------------------------------------------------------------- #

REPLACEMENTS: dict[str, str] = {
    "utilize": "use",
    "leverage": "use",
    "in order to": "to",
    "due to the fact that": "because",
    "at this point in time": "now",
    "for all intents and purposes": "effectively",
    "a lot of": "many",
    "a number of": "several",
    "really": "",
    "very": "",
    "just": "",
    "actually": "",
    "basically": "",
    "literally": "",
    "honestly": "",
    "simply": "",
    "kind of": "",
    "sort of": "",
    "kinda": "",
    "sorta": "",
    "maybe": "",
    "perhaps": "",
    "i think": "",
    "i guess": "",
    "i mean": "",
    "you know": "",
    "things": "(name them)",
    "thing": "(be specific)",
    "stuff": "(be specific)",
    "nice": "(use a precise adjective)",
    "good": "(use a precise adjective)",
    "bad": "(use a precise adjective)",
    "impactful": "(say the actual effect)",
}


def classify_token(tok: str) -> set[str]:
    """Return the set of tags for a single normalized token (may be empty)."""
    tags: set[str] = set()
    if tok in FILLED_PAUSES or tok in DISCOURSE_FILLERS:
        tags.add("filler")
    if tok in HEDGES:
        tags.add("hedge")
    if tok in WEASEL:
        tags.add("weasel")
    if tok in INTENSIFIERS:
        tags.add("intensifier")
    if tok in WEAK:
        tags.add("weak")
    return tags


def is_context_filler(t: "Transcript", i: int) -> bool:
    """Decide whether a context-sensitive token (like/so/well/right/okay) at index
    ``i`` is being used as a filler rather than as content.

    Heuristics (offline best-effort, no POS tagger required):
      * ``so``/``well``/``okay``/``ok``/``anyway`` -> filler when sentence-initial.
      * ``right`` -> filler when sentence-final (tag-question / verbal tic).
      * ``like`` -> filler only when sentence-initial, after a filled pause or after a
        hesitation gap, and never before a determiner/pronoun (a real comparison).
      * ``see`` -> filler only in "you see" (handled as a phrase) -> here returns False.
    """
    from .schema import is_sentence_final, is_sentence_initial  # local import avoids cycle

    words = t.words
    if i < 0 or i >= len(words):
        return False
    tok = words[i].normalized
    prev = words[i - 1].normalized if i > 0 else ""

    if tok in {"so", "well", "okay", "ok", "anyway", "anyways"}:
        return is_sentence_initial(t, i)
    if tok == "right":
        return is_sentence_final(t, i)
    if tok == "like":
        # 'like' is usually content (main verb "I like X", comparison/preposition
        # "looks like a", "cities like Paris"). Default to NOT a filler and only
        # treat it as a discourse filler with positive evidence.
        nxt = words[i + 1].normalized if i + 1 < len(words) else ""
        # A determiner/pronoun after 'like' marks the preposition (comparison) use.
        object_next = {
            "a", "an", "the", "this", "that", "these", "those", "my", "your",
            "his", "her", "our", "their", "him", "them", "it", "us", "you", "me",
        }
        # A determiner/pronoun right after 'like' is the preposition (comparison)
        # use ("like a dream", "like the others") -> always content.
        if nxt in object_next:
            return False
        if is_sentence_initial(t, i):
            return True
        if prev in FILLED_PAUSES or (i > 0 and words[i - 1].is_filled_pause):
            return True
        gap = t.gap_before(i)
        # Bracketed by a hesitation pause -> discourse filler; otherwise content.
        return gap > t.speaker_median_gap + 0.25 or gap > 0.45
    return False
