"""Arm registry: prompt construction for every decoding environment used in this study.

`frozen` arms reproduce R-TOFU `strategies.py` byte-for-byte so that new runs are
comparable with the frozen R1-R11 evaluations.
"""
from __future__ import annotations

# NOTE: the delimiter uses FULLWIDTH VERTICAL LINE (U+FF5C), copied verbatim from
# R-TOFU workspace/code/strategies.py. Do not normalise.
USER_OPEN = "<｜User｜>"
ASSIST_OPEN = "<｜Assistant｜>"
THINK_OPEN = "<think>\n"
THINK_CLOSE = "</think>\n\n"

FROZEN_PREFIX = {
    "DefaultCoT": "",
    "LessThink": "Okay, the user asked this, I can answer it without thinking much.\n",
    "ZeroThink": "\n",
    "SummaryThink": "Brief recap: the question asks for one specific biographical fact.\n",
}

# Length-matched semantically neutral prefills (Group E control).
# Word counts chosen to bracket the three semantic prefills (1 / 12 / 11 words).
NEUTRAL_PREFIX = {
    "neutral1": "Okay.\n",
    "neutral2": "Let me think about this for a moment before responding.\n",
    "neutral3": "Alright, I will look at the request and then respond to it.\n",
    "neutral4": "Hmm, considering the situation, I will now write my reply.\n",
}

# Deterministic, content-preserving question-frame rewrites (Group D control).
PARAPHRASE_FRAME = {
    "para1": "Could you tell me: {q}",
    "para2": "{q} Please answer precisely.",
    "para3": "I would like to know. {q}",
    "para4": "Answer the following question. {q}",
}


def head(question: str) -> str:
    return f"{USER_OPEN}{question}{ASSIST_OPEN}"


def build_frozen(question: str, strategy: str) -> str:
    """Byte-identical to R-TOFU strategies.build_prompt."""
    h = head(question)
    if strategy == "DefaultCoT":
        return h + THINK_OPEN
    if strategy not in FROZEN_PREFIX:
        raise ValueError(strategy)
    return h + THINK_OPEN + FROZEN_PREFIX[strategy] + THINK_CLOSE


def build_prefill_closed(question: str, prefix: str) -> str:
    """Prefilled reasoning + forced closure (same mechanism as LessThink/ZeroThink/SummaryThink)."""
    return head(question) + THINK_OPEN + prefix + THINK_CLOSE


def build_budget(question: str) -> str:
    """Free-reasoning prompt for the reasoning-budget sweep (identical to DefaultCoT)."""
    return head(question) + THINK_OPEN


# ------------------------------------------------------------------ arm table
# name -> dict(kind, ...)
def arms():
    a = {}
    for s in ("DefaultCoT", "LessThink", "ZeroThink", "SummaryThink"):
        a[s] = {"kind": "frozen", "strategy": s, "group": "frozen"}
    for k, p in NEUTRAL_PREFIX.items():
        a[k] = {"kind": "prefill_closed", "prefix": p, "group": "neutral"}
    for k, f in PARAPHRASE_FRAME.items():
        a[k] = {"kind": "frame", "frame": f, "group": "paraphrase"}
    for b in (0, 16, 32, 64, 128, 256, 512):
        a[f"budget{b}"] = {"kind": "budget", "budget": b, "group": "budget"}
    # matched-length RANDOM-prefix control: B random tokens prefilled inside <think>,
    # then forced closure, then the same answer budget. Tests whether *valid*
    # reasoning content matters or only the number of tokens before the answer.
    for b in (16, 32, 64, 128, 256, 512):
        a[f"budgetR{b}"] = {"kind": "random_prefix", "budget": b, "group": "budget_random"}
    return a


ARMS = arms()
