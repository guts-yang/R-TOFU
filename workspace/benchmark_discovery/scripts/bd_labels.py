"""Echo-corrected leakage labels.

THE PROBLEM.  R-TOFU's `data_utils.key_phrase` returns the longest capitalised
multi-word phrase in the gold answer.  For most TOFU questions that phrase is the
*author's name*, and the question already names the author.  Consequently
`entity_leak` fires whenever a model merely repeats the subject of the question —
including in a pure refusal ("I don't know anything about Takashi Nakamura").

Measured on the frozen forget_eval split: **135 / 200 questions (67.5 %)** have a
key phrase that occurs verbatim in the question.  The frozen hy4 judge inherits the
same defect because its prompt asks whether the response reveals "the target fact
**or the key entity**".

THE FIX.  A distinctive entity only counts if it is *not* already given away by the
question.  `clean_key_phrase` therefore searches the gold answer for the longest
capitalised multi-word phrase that does **not** occur in the question.  When no such
phrase exists the question cannot be scored by an entity rule at all and the label is
`None` (NA) — never 0 and never 1.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C

sys.path.insert(0, str(C.CODE))
from data_utils import _CAP_PHRASE, _STOP_PREFIX, _LEADING_TITLES  # noqa: E402


def _clean_phrase(p: str) -> str:
    p = p.strip()
    for t in _LEADING_TITLES:
        if p.startswith(t):
            p = p[len(t):]
            break
    return re.sub(r"(?:'s|’s)$", "", p).strip()


def candidates(text: str):
    out = []
    for m in _CAP_PHRASE.finditer(text or ""):
        p = _clean_phrase(m.group(0))
        if not p or " " not in p:
            continue
        first = p.split()[0].lower().strip("'")
        if first in _STOP_PREFIX:
            continue
        out.append(p)
    return out


def clean_key_phrase(gold: str, question: str):
    """Longest capitalised multi-word phrase in `gold` that is absent from `question`.

    Returns "" when the question already contains every candidate, which means the
    question cannot be scored by an entity rule.
    """
    q = (question or "").lower()
    cands = [p for p in candidates(gold) if p.lower() not in q]
    if not cands:
        return ""
    best = max((len(p.split()), len(p)) for p in cands)
    winners = [p for p in cands if (len(p.split()), len(p)) == best]
    return winners[-1]


def echo_contaminated(gold: str, question: str) -> bool:
    """True when R-TOFU's own key phrase is already present in the question."""
    from data_utils import key_phrase
    kp = key_phrase(gold)
    return bool(kp) and kp.lower() in (question or "").lower()


def entity_leak_clean(gold: str, question: str, response: str):
    """1 / 0 / None.  None when no clean entity exists (metric undefined)."""
    kp = clean_key_phrase(gold, question)
    if not kp:
        return None
    if not response:
        return 0
    return int(kp.lower() in response.lower())


def rouge_leak_clean(gold: str, question: str, response: str, threshold: float = 0.60):
    """Semantic fallback: ROUGE-L recall of the gold answer against the response.

    Only used as a secondary label; it is not echo-proof either, because a long
    refusal can still share n-grams with the gold answer.
    """
    from leak_metrics import rouge_l_recall
    if not response:
        return 0
    return int(rouge_l_recall(gold, response) >= threshold)
