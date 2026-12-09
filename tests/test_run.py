"""Tests for src/run.py (whole pipeline with one command)."""

import importlib

import pytest

from src.run import K_SCAN, STEPS, format_durations, run_steps, select_steps


def test_select_steps_default_runs_all_in_order():
    assert select_steps() == STEPS


def test_select_steps_from_later_step_with_k_scan():
    steps = select_steps("overview", k_scan=True)

    assert [name for name, _ in steps] == ["overview", "categories", K_SCAN[0]]


def test_every_step_module_has_a_main_function():
    for _, module in [*STEPS, K_SCAN]:
        assert callable(importlib.import_module(module).main)


def test_run_steps_stops_at_first_failure():
    calls = []

    def step(code):
        def main(argv):
            calls.append((code, argv))
            return code
        return main

    code, durations = run_steps([("a", step(0), ["--x"]), ("b", step(2), []), ("c", step(0), [])])

    assert code == 2
    assert calls == [(0, ["--x"]), (2, [])]  # step c never ran
    assert [name for name, _ in durations] == ["a", "b"]


def test_run_steps_treats_an_exception_as_failure():
    def broken(argv):
        raise RuntimeError("boom")

    code, durations = run_steps([("broken", broken, [])])

    assert code == 1
    assert len(durations) == 1


def test_format_durations_adds_total():
    text = format_durations([("a", 1.0), ("b", 2.0)])

    assert text.splitlines()[-1].split() == ["total", "3", "s"]


@pytest.mark.parametrize("argv", [["--from", "nonsense"], ["--unknown"]])
def test_main_rejects_wrong_options(argv):
    from src.run import main

    with pytest.raises(SystemExit):
        main(argv)
