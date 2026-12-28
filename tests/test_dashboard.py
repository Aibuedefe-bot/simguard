import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT, path
from src.models.predict import REASONS

pytestmark = pytest.mark.skipif(
    not (path("models") / "full.joblib").exists() or not (ROOT / "reports/dashboard.json").exists(), reason="train the model first")


def open_page(number):
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    radio = app.sidebar.radio[0]
    # AppTest shows options without evaluating them, so pick by position.
    return radio.set_value(radio.options[number]).run()


@pytest.mark.parametrize("number", [0, 1, 2, 3])
def test_every_page_opens(number):
    assert not open_page(number).exception


@pytest.mark.parametrize("example, level", [
    ("An ordinary customer", "LOW"), ("Lost phone, SIM replaced yesterday", "LOW"), ("A likely account takeover", "HIGH")])
def test_stories_give_the_expected_result(example, level):
    app = open_page(1)
    app.selectbox[0].select(example).run()
    assert not app.exception
    assert any(f"{level} risk" in b.value for b in [*app.success, *app.warning, *app.error])


def test_changing_an_input_changes_the_model_score():
    app = open_page(1)
    app.selectbox[0].select("A likely account takeover").run()
    before = app.metric[0].value
    app.number_input[0].set_value(5000)  # hours since the SIM was replaced
    app.number_input[1].set_value(0).run()  # one-time codes sent
    assert not app.exception
    assert app.metric[0].value != before


def test_a_file_is_scored():
    app = open_page(2)
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert sum(int(m.value.replace(",", "")) for m in app.metric) == 1000


def test_every_reason_has_plain_words():
    source = (ROOT / "dashboard/app.py").read_text(encoding="utf-8")
    assert all(f'"{code}":' in source for code in REASONS.values())
