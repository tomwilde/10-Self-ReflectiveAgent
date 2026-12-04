from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import openrouter

APP_PATH = Path(__file__).parents[1] / "app.py"


def test_app_offers_both_experiment_modes() -> None:
    at = AppTest.from_file(APP_PATH).run()

    assert not at.exception
    assert any("Word problems" in option for option in at.selectbox[0].options)
    assert any("Stale factual" in option for option in at.selectbox[0].options)
    assert not at.checkbox


def test_word_run_renders_comparison_and_telemetry(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(openrouter, "ask_openrouter", lambda prompt: "READY")
    at = AppTest.from_file(APP_PATH).run()
    at.button(key="start_run").click().run()

    assert not at.exception
    page_text = "\n".join(element.value for element in [*at.markdown, *at.subheader])
    metric_labels = "\n".join(element.label for element in at.metric)
    assert "Pass rate" in page_text
    assert "constraint" in page_text.lower()
    assert "answer-flip" in metric_labels.lower()
    assert at.dataframe
