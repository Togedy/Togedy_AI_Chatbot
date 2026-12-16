import pytest


@pytest.fixture(autouse=True)
def disable_live_llm_in_unit_tests(monkeypatch):
    import generate_answers

    def offline(**kwargs):
        raise RuntimeError("Unit tests do not make paid API calls")

    monkeypatch.setattr(generate_answers, "call_llm", offline)


@pytest.fixture(autouse=True)
def pin_regression_tests_to_2026_corpus(request, monkeypatch):
    """Existing regression tests check 2026 facts with year-less questions.
    Tests marked `all_years` see every registered academic year."""
    if request.node.get_closest_marker("all_years"):
        return
    import admission_year
    full = admission_year.catalog
    monkeypatch.setattr(admission_year, "catalog",
                        lambda: [r for r in full() if r["academic_year"] == 2026])


def pytest_configure(config):
    config.addinivalue_line("markers", "all_years: use every registered academic year")
