"""Successful DB initialization must not include URLs in diagnostic logs."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from bot_core.database.manager import DatabaseManager


@pytest.mark.asyncio
async def test_database_initialization_omits_url_and_sensitive_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("BOT_CORE_DISABLE_DB_BACKGROUND_LOOP", "1")
    credential_marker = "synthetic-db-password"
    database_url = f"sqlite+aiosqlite:///{tmp_path}/native.db?password={credential_marker}"
    manager = DatabaseManager(database_url)
    try:
        with caplog.at_level(logging.DEBUG, logger="bot_core.database.manager"):
            await manager.init_db(create=True)
        own_messages = "\n".join(
            record.getMessage()
            for record in caplog.records
            if record.name == "bot_core.database.manager"
        )
        assert "Database initialized" in own_messages
        assert credential_marker not in own_messages
        assert database_url not in own_messages
    finally:
        await manager.close()
