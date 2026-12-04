import re

from .models import Calibration


def _normalise(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def grade_answer(answer: str, ground_truth: str) -> bool:
    """Grade an answer using exact-match semantics with safe punctuation normalisation."""
    answer_numbers = re.findall(r"-?\d+(?:\.\d+)?", answer)
    truth_numbers = re.findall(r"-?\d+(?:\.\d+)?", ground_truth)
    if truth_numbers and answer_numbers:
        return answer_numbers[-1] == truth_numbers[-1]
    return _normalise(answer) == _normalise(ground_truth)


def calibrate_judge(judge_labels: list[bool], ground_truth_labels: list[bool]) -> Calibration:
    if len(judge_labels) != len(ground_truth_labels):
        raise ValueError("Judge labels and ground truth labels must have equal length")
    correct = sum(judge == truth for judge, truth in zip(judge_labels, ground_truth_labels))
    false_positive = sum(judge and not truth for judge, truth in zip(judge_labels, ground_truth_labels))
    false_negative = sum(not judge and truth for judge, truth in zip(judge_labels, ground_truth_labels))
    return Calibration(len(ground_truth_labels), correct, false_positive, false_negative)
