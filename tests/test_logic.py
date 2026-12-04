from src.agent import answer_flip_rate, critique_to_constraints, run_experiment
from src.datasets import load_dataset
from src.evaluation import calibrate_judge, grade_answer


def test_word_dataset_has_one_hundred_exactly_gradable_examples() -> None:
    examples = load_dataset("word", limit=100)

    assert len(examples) == 100
    assert all(example.ground_truth for example in examples)


def test_exact_match_grader_normalises_numeric_answers() -> None:
    assert grade_answer("The answer is $42.", "42") is True
    assert grade_answer("41", "42") is False


def test_critique_becomes_checkable_constraints() -> None:
    constraints = critique_to_constraints(
        "The response skipped multiplying the number of boxes by 3 and gave the wrong final answer."
    )

    assert constraints
    assert all(constraint.checkable for constraint in constraints)
    assert any("boxes" in constraint.text.lower() for constraint in constraints)


def test_answer_flip_rate_and_judge_calibration_are_grounded_in_examples() -> None:
    assert answer_flip_rate(["wrong", "right", "right", "wrong"]) == 2 / 3

    calibration = calibrate_judge([True, False, True], [True, True, False])
    assert calibration.sample_count == 3
    assert calibration.correct == 1
    assert calibration.false_positive == 1
    assert calibration.false_negative == 1


def test_demo_experiment_has_three_conditions_and_required_telemetry() -> None:
    result = run_experiment("word", limit=3, iterations=2)

    assert {row.condition for row in result.telemetry} == {
        "no-loop",
        "critique-only",
        "constraint-injected",
    }
    assert all(row.tokens >= 0 and row.latency_ms >= 0 for row in result.telemetry)
    assert all(hasattr(row, "constraint_violations") for row in result.telemetry)
    assert result.walkthrough.constraint_text
