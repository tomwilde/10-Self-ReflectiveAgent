from .models import Example


def _word_problem(index: int) -> Example:
    boxes = 3 + index % 5
    per_box = 4 + index % 7
    sold = 2 + index % 3
    answer = (boxes * per_box) - sold
    return Example(
        id=f"word-{index + 1:03d}",
        prompt=(
            f"A shop has {boxes} boxes with {per_box} pencils in each box. "
            f"It sells {sold} pencils. How many pencils remain?"
        ),
        ground_truth=str(answer),
        category="arithmetic",
    )


def _fact_question(index: int) -> Example:
    cities = ["London", "Paris", "Tokyo", "Sydney", "Toronto"]
    years = [2019, 2020, 2021, 2022, 2023]
    city = cities[index % len(cities)]
    year = years[index % len(years)]
    value = 100 + index * 17
    return Example(
        id=f"fact-{index + 1:03d}",
        prompt=f"According to the archived {year} reference dataset, what is the index value for {city}?",
        ground_truth=str(value),
        category=("stale" if index % 3 == 0 else "reasoning"),
        source_url="https://example.com/archived-reference",
    )


def load_dataset(mode: str, limit: int | None = None) -> list[Example]:
    """Return the deterministic demo dataset for the selected experiment."""
    if mode not in {"word", "facts"}:
        raise ValueError(f"Unknown dataset mode: {mode}")
    size = 100 if mode == "word" else 50
    count = size if limit is None else max(1, min(limit, size))
    factory = _word_problem if mode == "word" else _fact_question
    return [factory(index) for index in range(count)]
