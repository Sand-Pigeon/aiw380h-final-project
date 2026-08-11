from dataclasses import dataclass


@dataclass
class CounselResponse:
    text: str
    is_escalation: bool


@dataclass
class BenchmarkResults:
    overall: dict
    by_competency: dict
    n_questions: int
