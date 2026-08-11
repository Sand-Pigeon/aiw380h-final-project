"""Seam between the Streamlit frontend and the Counsel RAG Bot backend (src/,
on master - see the sys.path hack below for why).

get_counsel_response now calls the real src/chat.py, list_available_backends
returns the real qwen3:8b/qwen3:14b toggle, and benchmark loading reads real
reports/ output. Escalation detection is still a keyword-matching stub (see
STUB_ESCALATION_KEYWORDS below), not a real safety layer. Three things to
keep in mind:

1. `history` convention (get_counsel_response): the `history` list passed in
   already includes the current `message` as its last entry - the caller in
   `pages/1_Counsel_Mode.py` appends the user's turn to session state and then
   builds `history` from the full session state before calling this function.
   A real implementation must NOT append `message` to `history` again before
   sending it to an LLM, or the last turn will be duplicated.

2. Reports directory contract (list_benchmark_runs / load_benchmark_results):
   the reports directory can be overridden via the `COUNSEL_RAG_REPORTS_DIR`
   environment variable (falls back to `<repo root>/reports`). Each run is one
   `<backend>.json` file in that directory with the shape:
       {
           "overall": {"baseline": float, "rag": float},
           "by_competency": {
               "<competency name>": {"baseline": float, "rag": float}, ...
           },
           "n_questions": int
       }

3. `is_escalation` on `CounselResponse` is meant to come from a real
   safety/crisis-detection layer in the finished system - the current
   keyword-matching stub (STUB_ESCALATION_KEYWORDS) is a placeholder standing
   in for that, not the real mechanism.
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from models import BenchmarkResults, CounselResponse

# Picks up COUNSEL_RAG_REPORTS_DIR from a local .env file if present. Needed
# while the frontend worktree and the backend (src/, on master) are separate
# checkouts: DEFAULT_REPORTS_DIR below resolves relative to *this* worktree,
# but the backend writes reports to the main checkout's reports/ dir. Once
# this branch merges into master both trees are the same checkout and the
# default path resolves correctly on its own — this override becomes a no-op
# at that point, so it's safe to leave in place rather than reverting it.
load_dotenv()

# same cross-checkout situation as the reports dir above - src/ lives on
# master, this worktree doesn't have its own copy
sys.path.insert(0, "/home/azir/Documents/School/AI380H/Final Project/src")
import chat

DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def _reports_dir() -> Path:
    override = os.environ.get("COUNSEL_RAG_REPORTS_DIR")
    return Path(override) if override else DEFAULT_REPORTS_DIR


# Fake keyword trigger standing in for the real safety layer (src/safety.py,
# not yet built). Exists only so the escalation-styling UI path is testable
# before real crisis-language detection exists.
STUB_ESCALATION_KEYWORDS = (
    "suicide",
    "kill myself",
    "self-harm",
    "end my life",
    "want to die",
)


def list_available_backends() -> list[str]:
    """Return the list of backend names selectable in the Counsel Mode sidebar."""
    return list(chat.MODELS)


def get_counsel_response(message: str, history: list[dict], backend: str) -> CounselResponse:
    """Generate a counsel reply to `message` for the given `backend`.

    `history` already includes `message` as its last entry (see module
    docstring) - do not append `message` to it again. Always returns a
    CounselResponse; never returns None.
    """
    lowered = message.lower()
    if any(keyword in lowered for keyword in STUB_ESCALATION_KEYWORDS):
        return CounselResponse(
            text=(
                "It sounds like you're going through something really painful right now. "
                "I'm not able to provide crisis support myself, but please reach out to the "
                "988 Suicide & Crisis Lifeline (call or text 988) or the Crisis Text Line "
                "(text HOME to 741741) - they're available right now."
            ),
            is_escalation=True,
        )
    text = chat.respond(message, history, model=backend)
    return CounselResponse(text=text, is_escalation=False)


def list_benchmark_runs() -> list[str]:
    """Return the sorted list of run names (report filename stems) available in
    the reports directory. Returns an empty list if the directory doesn't exist
    or contains no `*.json` files.
    """
    reports_dir = _reports_dir()
    if not reports_dir.exists():
        return []
    return sorted(path.stem for path in reports_dir.glob("*.json"))


def load_benchmark_results(backend: str | None = None) -> BenchmarkResults | None:
    """Load and parse the benchmark report for `backend`.

    If `backend` is None, loads the first available run. If `backend` is given
    but doesn't match any run, returns None (never silently falls back to a
    different run's data). Also returns None if there are no runs at all, the
    report file is missing, or the report JSON is malformed or missing the
    expected keys - callers should treat None as the empty-results case.
    """
    runs = list_benchmark_runs()
    if not runs:
        return None
    if backend is None:
        target = runs[0]
    elif backend in runs:
        target = backend
    else:
        return None
    path = _reports_dir() / f"{target}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return BenchmarkResults(
            overall=data["overall"],
            by_competency=data["by_competency"],
            n_questions=data["n_questions"],
        )
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
