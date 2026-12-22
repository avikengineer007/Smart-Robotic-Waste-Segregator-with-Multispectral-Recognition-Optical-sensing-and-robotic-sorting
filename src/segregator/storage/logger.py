"""SQLite event logger for classification results, sensor values, and latency."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class SQLiteLogger:
    def __init__(self, db_path: str | Path = "data/segregator.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sort_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    metal_triggered INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    result TEXT NOT NULL,
                    spectrum_json TEXT
                )
                """
            )

    def log_event(
        self,
        predicted_class: str,
        confidence: float,
        metal_triggered: bool,
        latency_ms: float,
        result: str = "sorted",
        spectrum: list[float] | None = None,
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO sort_events
                (timestamp, predicted_class, confidence, metal_triggered, latency_ms, result, spectrum_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    predicted_class,
                    float(confidence),
                    int(metal_triggered),
                    float(latency_ms),
                    result,
                    json.dumps(spectrum) if spectrum is not None else None,
                ),
            )

    def recent_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM sort_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]
