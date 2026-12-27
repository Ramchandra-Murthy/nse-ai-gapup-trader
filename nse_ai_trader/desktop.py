"""RunTUI desktop shell for the NSE AI gap-up research system.

The desktop is deliberately a thin presentation layer. Existing scanner, model,
universe, watchlist and paper-trading code remain the source of truth.
"""
from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

from runtui import App, Button, Container, Label, Window, VBoxLayout


class TradingDesktop(App):
    def __init__(self) -> None:
        super().__init__(theme="dark")
        self._worker: threading.Thread | None = None
        self._worker_result: dict[str, str] = {}
        self._status: Label | None = None
        self._output: Label | None = None
        self._summary: Label | None = None
        self._poll_handle = None

    def on_ready(self) -> None:
        content = Container(width=86, height=22)
        content._layout_manager = VBoxLayout(spacing=0)

        title = Label("NSE AI TRADING DESKTOP  |  GAP-UP RESEARCH + PAPER TRADING",
                      width=86, height=2, bold=True)
        subtitle = Label("Backend: nse_ai_gapup_trader  |  Data provider: Yahoo Finance  |  Orders: PAPER ONLY",
                         width=86, height=1)
        self._summary = Label(self._read_summary(), width=86, height=3)
        self._status = Label("Ready. Run Doctor before using market-data functions.",
                             width=86, height=2, bold=True)
        self._output = Label("Select an action below. Long-running tasks execute in the background.",
                             width=86, height=5)

        content.add_child(title)
        content.add_child(subtitle)
        content.add_child(self._summary)
        content.add_child(self._status)
        content.add_child(self._output)
        content.add_child(Button("1. Doctor / connectivity check", width=86, height=1,
                                 on_click=lambda: self._start_task("doctor")))
        content.add_child(Button("2. Run AI stock scan", width=86, height=1,
                                 on_click=lambda: self._start_task("scan")))
        content.add_child(Button("3. Train / refresh model", width=86, height=1,
                                 on_click=lambda: self._start_task("train")))
        content.add_child(Button("4. Backtest strategy", width=86, height=1,
                                 on_click=lambda: self._start_task("backtest")))
        content.add_child(Button("5. Show watchlist", width=86, height=1,
                                 on_click=lambda: self._start_task("watch", "list")))
        content.add_child(Button("6. Open existing web dashboard", width=86, height=1,
                                 on_click=lambda: self._start_task("dashboard", "--help")))
        content.add_child(Label("Ctrl+Q: quit  |  This interface never submits broker orders.",
                                width=86, height=1))

        window = Window(title="NSE AI Trading Desktop", x=1, y=1,
                        width=90, height=25, resizable=True)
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
        return (f"Universe is loaded by the backend at task start. Model AUC: {auc_text}  |  "
                f"Watchlist entries: {len(watchlist.items)}  |  Data folder: {Path(cfg.data_dir)}")

    def _start_task(self, *args: str) -> None:
        if self._worker and self._worker.is_alive():
            if self._status:
                self._status.text = "A task is already running. Please wait for it to finish."
            self.invalidate_all()
            return

        self._worker_result = {}
        if self._status:
            self._status.text = f"Running: python -m nse_ai_trader {' '.join(args)}"
        if self._output:
            self._output.text = "Working... the UI remains responsive."
        self.invalidate_all()

        def work() -> None:
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "nse_ai_trader", *args],
                    capture_output=True, text=True, timeout=900, check=False,
                )
                self._worker_result["text"] = (proc.stdout + "\n" + proc.stderr).strip()[-1800:]
                self._worker_result["status"] = f"Finished with exit code {proc.returncode}."
            except subprocess.TimeoutExpired:
                self._worker_result["text"] = "Task exceeded the 15-minute safety timeout."
                self._worker_result["status"] = "Timed out."
            except Exception as exc:  # surface runtime errors in the desktop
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
