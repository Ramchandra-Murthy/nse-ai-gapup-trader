"""Runs the agent-core self-tests (tests/core_scripts/*.py) in separate processes so their module-level
setup cannot interfere with the other tests.   python -m unittest discover -s tests -v"""
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent / "core_scripts"
EXPECT = {"offline": "ALL TESTS PASSED", "briefing": "BRIEFING TESTS PASSED",
          "paper": "PAPER TRADING TESTS PASSED", "sweep": "SWEEP TESTS PASSED"}


class CoreScripts(unittest.TestCase):
    def _run(self, name):
        r = subprocess.run([sys.executable, str(HERE / f"{name}.py")], capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-1500:])
        self.assertIn(EXPECT[name], r.stdout)

    def test_core_loop_and_calculator(self): self._run("offline")
    def test_briefing_tools(self): self._run("briefing")
    def test_orb_vwap_rules(self): self._run("paper")
    def test_param_sweep(self): self._run("sweep")


if __name__ == "__main__":
    unittest.main()
