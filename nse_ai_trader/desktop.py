"""RunTUI desktop shell for the NSE AI gap-up research system.

This is a thin UI over the existing CLI/backend. It does not place broker orders.
"""
from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

from runtui import App, Button, Container, Label, TextArea, Window, VBoxLayout

DESKTOP_PARAMS = {
    "capital": 10000.0,
    "risk_per_trade": 0.01,
    "max_positions": 2,
    "max_position_pct": 0.50,
    "daily_loss_limit": 0.02,
    "target_r": 2.0,
    "square_off": "15:15:00",
}


class TradingDesktop(App):
    def __init__(self) -> None:
        super().__init__(theme="dark")
        self._worker: threading.Thread | None = None
        self._worker_result: dict[str, str] = {}
        self._status: Label | None = None
        self._output: TextArea | None = None
        self._summary: Label | None = None
        self._poll_handle = None
        self._params_path = Path("data") / "desktop_risk_params.json"

    def on_ready(self) -> None:
        from .config import Config

        Config().ensure_dirs()
        self._params_path.write_text(
            __import__("json").dumps(DESKTOP_PARAMS, indent=2), encoding="utf-8"
        )

        content = Container(width=74, height=20)
        content._layout_manager = VBoxLayout(spacing=0)
        content.add_child(Label("NSE AI TRADING DESKTOP | GAP-UP RESEARCH", width=74, height=1, bold=True))
        content.add_child(Label("Backend: nse_ai_gapup_trader | Yahoo Finance | PAPER ONLY", width=74, height=1))
        self._summary = Label(self._read_summary(), width=74, height=2)
        content.add_child(self._summary)
        self._status = Label("Ready. Run Doctor before using market-data functions.", width=74, height=1, bold=True)
        content.add_child(self._status)

        self._output = TextArea(
            "Task output will appear here. The desktop remains responsive while commands run.",
            width=74, height=6, readonly=True, word_wrap=True,
        )
        self._output.flex = 1
        content.add_child(self._output)

        actions = [
            ("1. Doctor / connectivity check", ("doctor",)),
            ("2. Run AI stock scan", ("scan",)),
            ("3. Train / refresh model", ("train",)),
            ("4. Backtest strategy", ("backtest",)),
            ("5. Show watchlist", ("watch", "list")),
        ]
        for caption, command in actions:
            content.add_child(Button(caption, width=74, height=1,
                                     on_click=lambda cmd=command: self._start_task(*cmd)))
        content.add_child(Label("Risk preset: ₹10,000 capital | ₹100 risk/trade | 2 positions | ₹200 daily loss cap",
                                width=74, height=1))
        content.add_child(Label("Ctrl+Q: quit | Live broker execution is not available.", width=74, height=1))

        window = Window(title="NSE AI Trading Desktop", x=0, y=0,
                        width=78, height=23, resizable=True)
        window.set_content(content)
        self.add_window(window)

    def _read_summary(self) -> str:
        from .config import Config
        from .model import GapModel
        from .watchlist import Watchlist

        cfg = Config()
        model = GapModel.load(cfg.model_path)
        holdout = getattr(model, "holdout", {}) if model else {}
        auc = holdout.get("auc")
        auc_text = f"{auc:.3f}" if isinstance(auc, (int, float)) else "not trained"
        watchlist = Watchlist(cfg.watchlist_path)
        return f"Model holdout AUC: {auc_text} | Watchlist: {len(watchlist.items)} | Data: {cfg.data_dir}"

    def _start_task(self, *args: str) -> None:
        if self._worker and self._worker.is_alive():
            if self._status:
                self._status.text = "A task is already running. Wait for it to finish."
            self.invalidate_all()
            return

        self._worker_result = {}
        if self._status:
            self._status.text = f"Running: nse_ai_trader {' '.join(args)}"
        if self._output:
            self._output.text = "Working...\nThe interface remains responsive."
        self.invalidate_all()

        def work() -> None:
            try:
                command = [
                    sys.executable, "-m", "nse_ai_trader",
                    "--params", str(self._params_path), *args,
                ]
                proc = subprocess.run(
                    command, capture_output=True, text=True, timeout=900, check=False,
                )
                self._worker_result["text"] = (proc.stdout + "\n" + proc.stderr).strip()[-12000:]
                self._worker_result["status"] = f"Finished (exit code {proc.returncode})."
            except subprocess.TimeoutExpired:
                self._worker_result["text"] = "Task exceeded the 15-minute safety timeout."
                self._worker_result["status"] = "Timed out."
            except Exception as exc:
                self._worker_result["text"] = repr(exc)
                self._worker_result["status"] = "Task failed."

        self._worker = threading.Thread(target=work, daemon=True)
        self._worker.start()
        self._poll_handle = self.set_interval(0.5, self._poll_task)

    def _poll_task(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        if self._poll_handle:
            self._poll_handle.cancel()
            self._poll_handle = None
        if self._status:
            self._status.text = self._worker_result.get("status", "Task finished.")
        if self._output:
            self._output.text = self._worker_result.get("text", "No output returned.")
        if self._summary:
            self._summary.text = self._read_summary()
        self.invalidate_all()


def main() -> None:
    TradingDesktop().run()


if __name__ == "__main__":
    main()
