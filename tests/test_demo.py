"""The Streamlit demo's simulated sign-in. Runs only when Streamlit is installed
(``pip install -r demo/requirements.txt``); no AWS calls."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "demo" / "app.py")


class FakeSupervisor:
    """Stands in for the supervisor: records its account and the turns it saw."""

    def __init__(self, account):
        self.account, self.history = account, []

    def __call__(self, text):
        self.history.append(text)
        return f"{self.account}: turn {len(self.history)}"


@pytest.fixture
def built(monkeypatch):
    import agents.config
    import agents.supervisor

    supervisors = []

    def fake_build(config=None, callback_handler=None, session_account=None):
        supervisors.append(FakeSupervisor(session_account))
        return supervisors[-1]

    monkeypatch.setattr(agents.supervisor, "build_supervisor", fake_build)
    monkeypatch.setattr(agents.config, "load_config", lambda: None)
    return supervisors


def test_defaults_to_not_signed_in(built):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert at.sidebar.selectbox[0].value == "Not signed in"
    at.chat_input[0].set_value("hello").run()
    assert [s.account for s in built] == [None]


def test_every_sign_in_change_starts_a_new_conversation(built):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.selectbox[0].select("ACC-100123").run()
    at.chat_input[0].set_value("hello").run()
    # Away and back again without sending anything in between.
    at.sidebar.selectbox[0].select("ACC-100456").run()
    at.sidebar.selectbox[0].select("ACC-100123").run()
    at.chat_input[0].set_value("again").run()

    assert [(s.account, s.history) for s in built] == [("ACC-100123", ["hello"]), ("ACC-100123", ["again"])]
    assert [m.markdown[0].value for m in at.chat_message] == ["again", "ACC-100123: turn 1"]
