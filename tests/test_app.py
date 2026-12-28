"""Smoke tests: the dashboard must run for every filter without errors."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.mark.parametrize("language", ["All", "English", "Chinese"])
def test_dashboard_runs_for_language(language):
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.sidebar.selectbox[0].select(language).run()
    assert not app.exception


def test_no_model_selected_shows_a_warning():
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.sidebar.multiselect[0].set_value([]).run()
    assert not app.exception
    assert "No conversations" in app.warning[0].value
