from dataclasses import dataclass, field


@dataclass(frozen=True)
class Example:
    id: str
    prompt: str
    ground_truth: str
    category: str = "reasoning"
    source_url: str | None = None


@dataclass(frozen=True)
class Constraint:
    text: str
    checkable: bool = True


@dataclass(frozen=True)
class TelemetryRow:
    condition: str
    iteration: int
    score: float
    constraint_violations: int
    answer_changes: int
    answer_flip_rate: float
    tokens: int
    latency_ms: float
    cost_usd: float


@dataclass(frozen=True)
class Walkthrough:
    example_id: str
    prompt: str
    initial_answer: str
    final_answer: str
    ground_truth: str
    critique: str
    constraint_text: str
    repaired_step: str


@dataclass(frozen=True)
class Calibration:
    sample_count: int
    correct: int
    false_positive: int
    false_negative: int


@dataclass
class ExperimentResult:
    mode: str
    examples: list[Example]
    telemetry: list[TelemetryRow]
    walkthrough: Walkthrough
    calibration: Calibration
    answers_by_condition: dict[str, list[list[str]]] = field(default_factory=dict)
    error_breakdown: dict[str, dict[str, int]] = field(default_factory=dict)
    lookup_count: int = 0
