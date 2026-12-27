"""Failures in CVM or B3 must be visible without holding back the other one."""

from datetime import date, timedelta

import pytest
import requests

import update
from src import p1_cvm as p1
from src import p3_b3 as p3


def respond(status, text=""):
    response = requests.Response()
    response.status_code = status
    response._content = text.encode()
    return lambda *args, **kwargs: response


def fail():
    raise requests.ConnectionError("down")


def test_a_failed_step_does_not_stop_the_next_one():
    done = []
    failed = update.run_all({"cvm": fail, "b3": lambda: done.append("b3")})
    assert failed == ["cvm"]
    assert done == ["b3"]


def test_main_exits_with_error_if_a_step_fails(monkeypatch):
    monkeypatch.setattr(update, "update_financials", lambda: None)
    monkeypatch.setattr(p3, "run", fail)
    with pytest.raises(SystemExit, match="B3"):
        update.main()


@pytest.mark.parametrize("status", [403, 404, 503])
def test_cvm_error_status_is_a_failure(monkeypatch, status):
    monkeypatch.setattr(p1.session, "get", respond(status))
    with pytest.raises(requests.HTTPError):
        p1.run()


def test_cvm_page_without_files_is_a_failure(monkeypatch):
    monkeypatch.setattr(p1.session, "get", respond(200, "<html></html>"))
    with pytest.raises(RuntimeError, match="No files found"):
        p1.run()


def test_b3_listing_error_is_a_failure(monkeypatch):
    monkeypatch.setattr(p3.session, "get", respond(403))
    with pytest.raises(requests.HTTPError):
        p3.get_listed_df()


def test_days_without_a_session_are_skipped(monkeypatch, tmp_path):
    holiday = date.today() - timedelta(days=1)
    monkeypatch.setattr(
        p3, "save_trades_file", lambda day: None if day == holiday else tmp_path
    )
    assert p3.save_last_trades_file() == tmp_path


def test_no_session_at_all_is_a_failure(monkeypatch):
    monkeypatch.setattr(p3.session, "get", respond(404))
    with pytest.raises(RuntimeError, match="Nenhum pregão"):
        p3.save_last_trades_file()
