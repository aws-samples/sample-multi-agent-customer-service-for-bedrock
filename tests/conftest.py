"""Shared fixtures. The tests make no AWS calls."""

from __future__ import annotations

import pytest

from agents import mock_data


@pytest.fixture(autouse=True)
def empty_datastore():
    """Start and end every test with no bookings, tickets or transfers."""
    tables = (mock_data.BOOKINGS, mock_data.TICKETS, mock_data.TRANSFERS)
    for table in tables:
        table.clear()
    yield
    for table in tables:
        table.clear()
