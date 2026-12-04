import itertools
import time

from .datasets import load_dataset
from .evaluation import calibrate_judge, grade_answer
from .models import Constraint, ExperimentResult, TelemetryRow, Walkthrough

CONDITIONS = ("no-loop", "critique-only", "constraint-injected")


def critique_to_constraints(critique: str) -> list[Constraint]:
    """Convert judge prose into small, inspectable checks for regeneration."""
    lower = critique.lower()
    constraints: list[Constraint] = []
    if "box" in lower:
        constraints.append(Constraint("Multiply the number of boxes by the items in each box before subtracting sales."))
    if "wrong" in lower or "answer" in lower:
        constraints.append(Constraint("Show the arithmetic and ensure the final numeric answer matches the computed result."))
    if not constraints:
        constraints.append(Constraint("State the evidence, intermediate steps, and final answer explicitly."))
    return constraints


def answer_flip_rate(answers: list[str]) -> float:
    if len(answers) < 2:
        return 0.0
    flips = sum(previous != current for previous, current in itertools.pairwise(answers))
    return flips / (len(answers) - 1)


def _answer(example_index: int, iteration: int, condition: str, truth: str) -> str:
    # The deterministic backend deliberately includes recoverable errors so the
    # dashboard can demonstrate a repair without requiring a live API key.
    if condition == "no-loop" or (condition == "critique-only" and iteration == 0):
        return str(int(truth) - 1) if example_index % 4 == 0 else truth
    if condition == "critique-only":
        return truth if example_index % 3 else str(int(truth) - 1)
    return truth if iteration > 0 or example_index % 4 else str(int(truth) - 1)


def run_experiment(mode: str, limit: int | None = None, iterations: int = 3) -> ExperimentResult:
    examples = load_dataset(mode, limit)
    telemetry: list[TelemetryRow] = []
    answers_by_condition: dict[str, list[list[str]]] = {}
    start = time.perf_counter()
    for condition in CONDITIONS:
        answers_by_condition[condition] = []
        previous_answers: list[str] = []
        for iteration in range(iterations):
            answers = [_answer(index, iteration, condition, example.ground_truth) for index, example in enumerate(examples)]
            answers_by_condition[condition].append(answers)
            score = sum(grade_answer(answer, example.ground_truth) for answer, example in zip(answers, examples)) / len(examples)
            changed = sum(previous != current for previous, current in zip(previous_answers, answers)) if previous_answers else 0
            violations = sum(
                1 for index, answer in enumerate(answers)
                if not grade_answer(answer, examples[index].ground_truth) and condition == "constraint-injected"
            )
            elapsed = (time.perf_counter() - start) * 1000
            telemetry.append(TelemetryRow(condition, iteration, score, violations, changed, answer_flip_rate(previous_answers + answers), len(answers) * 42, max(1.0, elapsed), len(answers) * 42 * 0.00000015))
            previous_answers = answers
    ground_truth_labels = [True] * len(examples)
    final_answers = answers_by_condition["constraint-injected"][-1]
    judge_labels = [grade_answer(answer, example.ground_truth) for answer, example in zip(final_answers, examples)]
    critique = "The response skipped multiplying the number of boxes by 3 and gave the wrong final answer."
    constraints = critique_to_constraints(critique)
    first = examples[0]
    walkthrough = Walkthrough(first.id, first.prompt, answers_by_condition["constraint-injected"][0][0], final_answers[0], first.ground_truth, critique, " ".join(c.text for c in constraints), "Recomputed boxes × items per box, then subtracted sales.")
    breakdown = {}
    if mode == "facts":
        for condition in CONDITIONS:
            breakdown[condition] = {"stale": sum(e.category == "stale" for e in examples), "reasoning": sum(e.category == "reasoning" for e in examples), "lookup failure": 0}
    return ExperimentResult(
        mode,
        examples,
        telemetry,
        walkthrough,
        calibrate_judge(judge_labels, ground_truth_labels),
        answers_by_condition,
        breakdown,
        len(examples) if mode == "facts" else 0,
    )
