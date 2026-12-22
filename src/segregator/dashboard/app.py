"""FastAPI dashboard for live status, bin counts, start/stop, and manual override."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from segregator.control.state_machine import SegregatorStateMachine
from segregator.storage.logger import SQLiteLogger


def create_app(sm: SegregatorStateMachine, logger: SQLiteLogger) -> FastAPI:
    app = FastAPI(title="Smart Robotic Waste Segregator")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return """
        <html>
          <head><title>Smart Waste Segregator</title></head>
          <body style="font-family: sans-serif; margin: 2rem;">
            <h1>Smart Robotic Waste Segregator</h1>
            <p>Use <code>/status</code>, <code>/start</code>, <code>/stop</code>,
               <code>/reset_estop</code>, <code>/override/{target_class}</code>,
               and <code>/logs</code>.</p>
          </body>
        </html>
        """

    @app.get("/status")
    def status() -> dict[str, Any]:
        return {
            "state": sm.state.name,
            "bin_counts": sm.bin_counts,
            "last_result": asdict(sm.last_result) if sm.last_result else None,
            "last_error": sm.last_error,
        }

    @app.post("/start")
    def start() -> dict[str, str]:
        try:
            sm.start()
            return {"state": sm.state.name}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/stop")
    def stop() -> dict[str, str]:
        sm.stop()
        return {"state": sm.state.name}

    @app.post("/reset_estop")
    def reset_estop() -> dict[str, str]:
        try:
            sm.reset_estop()
            return {"state": sm.state.name}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/override/{target_class}")
    def manual_override(target_class: str) -> dict[str, Any]:
        if target_class not in sm.config.system.classes:
            raise HTTPException(status_code=400, detail=f"Unknown class: {target_class}")
        sm.motion.pick_and_place(target_class)
        sm.bin_counts[target_class] = sm.bin_counts.get(target_class, 0) + 1
        logger.log_event(
            predicted_class=target_class,
            confidence=1.0,
            metal_triggered=False,
            latency_ms=0.0,
            result="manual_override",
        )
        return {"sorted_to": target_class, "bin_counts": sm.bin_counts}

    @app.get("/logs")
    def logs(limit: int = 20) -> list[dict[str, Any]]:
        return logger.recent_events(limit=limit)

    return app
