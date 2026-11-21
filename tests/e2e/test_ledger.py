# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Cleanup reporting of the ledger; these run without a target instance."""

from unittest import mock

import httpx
import pytest

from tests.e2e.client import E2EClient
from tests.e2e.config import E2ESettings
from tests.e2e.lifecycle import HEALTH_ATTEMPTS, Ledger, TeardownError, installed
from tests.e2e.scenarios import upgrade_set

BASE_URL = "http://127.0.0.1:9999"


@pytest.fixture
def client() -> mock.MagicMock:
    _mock_client = mock.MagicMock(spec=E2EClient)
    _mock_client.settings = E2ESettings(base_url=BASE_URL, log_dir="")
    return _mock_client


@pytest.fixture
def ledger(client: mock.MagicMock) -> Ledger:
    _ledger = Ledger(client)
    _ledger.models = [("ollama", "smollm2:135m"), ("rerank", "ms-marco")]
    _ledger.services = ["ollama", "rerank"]
    return _ledger


@mock.patch("tests.e2e.lifecycle.time.sleep")
def test_sweep_reports_unreachable_infra_once(mock_sleep: mock.MagicMock, client: mock.MagicMock, ledger: Ledger) -> None:
    client.health.return_value = False

    errors = ledger.sweep()

    assert errors == [f"{BASE_URL} is unreachable; not removed: models ollama/smollm2:135m, rerank/ms-marco; services ollama, rerank"]
    assert client.health.call_count == HEALTH_ATTEMPTS
    assert mock_sleep.call_count == HEALTH_ATTEMPTS - 1
    assert client.uninstall_model.call_count == 0
    assert client.uninstall_service.call_count == 0
    assert ledger.models == [("ollama", "smollm2:135m"), ("rerank", "ms-marco")]
    assert ledger.services == ["ollama", "rerank"]


@mock.patch("tests.e2e.lifecycle.time.sleep")
def test_sweep_removes_when_infra_answers_after_a_failed_health_check(
    mock_sleep: mock.MagicMock, client: mock.MagicMock, ledger: Ledger
) -> None:
    client.health.side_effect = [False, True]

    errors = ledger.sweep()

    assert errors == []
    assert mock_sleep.call_count == 1
    assert client.uninstall_service.call_args_list == [mock.call("ollama"), mock.call("rerank")]
    assert ledger.models == []
    assert ledger.services == []


def test_sweep_reports_each_removal_error_when_infra_answers(client: mock.MagicMock, ledger: Ledger) -> None:
    client.health.return_value = True
    client.uninstall_model.side_effect = httpx.ReadTimeout("timed out")
    client.get_service.return_value.is_installed = True
    client.model_installed.return_value = True

    errors = ledger.sweep()

    assert errors == ["model ollama/smollm2:135m: timed out", "model rerank/ms-marco: timed out"]
    assert client.uninstall_service.call_args_list == [mock.call("ollama"), mock.call("rerank")]
    assert ledger.services == []


def test_sweep_skips_health_check_when_nothing_is_left(client: mock.MagicMock) -> None:
    _ledger = Ledger(client)

    errors = _ledger.sweep()

    assert errors == []
    assert client.health.call_count == 0


@mock.patch("tests.e2e.lifecycle.time.sleep")
def test_installed_reports_only_its_own_leftovers_when_infra_is_unreachable(
    mock_sleep: mock.MagicMock, client: mock.MagicMock, ledger: Ledger
) -> None:
    chat, embeddings = upgrade_set("gate")
    ledger.models = [("rerank", "ms-marco")]
    ledger.services = ["rerank"]
    client.health.return_value = False

    with pytest.raises(TeardownError) as excinfo, installed(client, ledger, chat, embeddings):
        pass

    assert str(excinfo.value) == (
        f"{chat.id}, {embeddings.id}: {BASE_URL} is unreachable; not removed: "
        f"models ollama/{chat.model_id}, ollama/{embeddings.model_id}; services ollama"
    )
    assert client.uninstall_model.call_count == 0
    assert client.uninstall_service.call_count == 0
    assert ledger.models == [("rerank", "ms-marco"), ("ollama", chat.model_id), ("ollama", embeddings.model_id)]
    assert ledger.services == ["rerank", "ollama"]


@mock.patch("tests.e2e.lifecycle.time.sleep")
def test_installed_keeps_the_body_error_and_notes_unreachable_infra_once(mock_sleep: mock.MagicMock, client: mock.MagicMock) -> None:
    chat, _ = upgrade_set("gate")
    _ledger = Ledger(client)
    client.health.return_value = False

    with pytest.raises(AssertionError, match="boom") as excinfo, installed(client, _ledger, chat):
        raise AssertionError("boom")

    teardown_notes = [note for note in excinfo.value.__notes__ if note.startswith("teardown: ")]
    assert teardown_notes == [f"teardown: {BASE_URL} is unreachable; not removed: models ollama/{chat.model_id}; services ollama"]
    assert client.uninstall_model.call_count == 0
    assert client.uninstall_service.call_count == 0
