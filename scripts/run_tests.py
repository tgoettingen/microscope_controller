#!/usr/bin/env python3
"""Run the repository's unittest suites by category."""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
sys.path.insert(0, str(ROOT))
GUI_TEST_FILES = {
    "test_excitation_pwm.py",
    "test_multiaxis_axis_controls.py",
    "test_multiaxis_button_state.py",
    "test_multiaxis_plot_start.py",
    "test_stage_control_responsive.py",
}
STORAGE_TEST_FILES = {"test_multichannel_saver.py"}


def build_suite(category: str) -> unittest.TestSuite:
    test_files = sorted(TESTS.glob("test_*.py"))
    if category == "core":
        test_files = [
            path
            for path in test_files
            if path.name not in GUI_TEST_FILES | STORAGE_TEST_FILES
        ]
    elif category == "gui":
        test_files = [
            path
            for path in test_files
            if path.name in GUI_TEST_FILES or path.name.startswith("test_gui_")
        ]
    elif category == "storage":
        test_files = [path for path in test_files if path.name in STORAGE_TEST_FILES]

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for path in test_files:
        print(f"Loading {path.name}", flush=True)
        suite.addTests(loader.discover(str(TESTS), pattern=path.name))
    return suite


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "category",
        choices=("core", "gui", "storage", "all"),
        help="Run core, Qt GUI, storage, or all tests",
    )
    args = parser.parse_args()

    if not TESTS.is_dir():
        parser.error(f"test directory not found: {TESTS}")
    suite = build_suite(args.category)
    if suite.countTestCases() == 0:
        print(f"No tests found for category: {args.category}", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
