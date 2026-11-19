# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import gc

import pytest

from server.services_manager import ServicesManager


def pytest_collection_finish(session: pytest.Session) -> None:
    """Move everything allocated during import/collection out of the GC's reach.

    Thousands of long-lived objects (modules, pydantic schemas, collected items) otherwise get
    rescanned by every full collection while tests run, adding ~1s to the suite.
    """
    gc.collect()
    gc.freeze()


@pytest.fixture
def services_manager() -> ServicesManager:
    return ServicesManager()
