"""Run the whole pipeline with one command, step by step in a fixed order.

Run from the project root:
    python -m src.run                      # all steps
    python -m src.run --from topics        # start at a later step
    python -m src.run --k-scan             # also run the long k scan (about 20 minutes)

Each step is the main() of its module, which can still be run on its own.
The pipeline stops at the first failing step, so that later steps never work
on outdated results. At the end the duration of every step is logged.
"""

import argparse
import importlib
import logging
import time
from collections.abc import Callable, Sequence

logger = logging.getLogger(__name__)

# (name, module) in the order they depend on each other
STEPS = [
    ("download", "src.data.download"),
    ("preprocessing", "src.preprocessing.pipeline"),
    ("vectorization", "src.vectorization.pipeline"),
    ("topics", "src.topics.pipeline"),
    ("overview", "src.evaluation.overview"),
    ("categories", "src.evaluation.categories"),
]
K_SCAN = ("k_scan", "src.evaluation.k_scan")


def select_steps(start: str | None = None, k_scan: bool = False) -> list[tuple[str, str]]:
    """The steps from `start` on (all if None), plus the k scan at the end if asked for."""
    names = [name for name, _ in STEPS]
    first = names.index(start) if start else 0
    return STEPS[first:] + ([K_SCAN] if k_scan else [])


def run_steps(steps: Sequence[tuple[str, Callable[[list[str]], int], list[str]]]) -> tuple[int, list[tuple[str, float]]]:
    """Run (name, main function, arguments) one after another.

    Returns the exit code (0 = all steps succeeded) and the duration of each
    step that ran. Stops at the first step that fails or raises an error.
    """
    durations = []
    for name, step, argv in steps:
        logger.info("=== Step %s ===", name)
        started = time.perf_counter()
        try:
            code = step(argv)
        except Exception:
            logger.exception("Step %s raised an error, stopping", name)
            code = 1
        durations.append((name, time.perf_counter() - started))
        if code != 0:
            logger.error("Step %s failed (exit code %s), later steps are skipped", name, code)
            return code, durations
    return 0, durations


def format_durations(durations: Sequence[tuple[str, float]]) -> str:
    """Durations as a small table with the total in the last row."""
    rows = [*durations, ("total", sum(seconds for _, seconds in durations))]
    return "\n".join(f"  {name:<15}{seconds:>7.0f} s" for name, seconds in rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", choices=[name for name, _ in STEPS],
                        help="first step to run (default: download)")
    parser.add_argument("--k-scan", action="store_true", help="also run the k scan at the end")
    parser.add_argument("--allow-mismatch", action="store_true",
                        help="passed to the download: keep data with another checksum")
    args = parser.parse_args(argv)

    steps = []
    for name, module in select_steps(args.start, args.k_scan):
        step_argv = ["--allow-mismatch"] if name == "download" and args.allow_mismatch else []
        steps.append((name, importlib.import_module(module).main, step_argv))

    code, durations = run_steps(steps)
    logger.info("Duration per step:\n%s", format_durations(durations))
    return code


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # logs every HTTP request
    logging.getLogger("gensim").setLevel(logging.WARNING)  # logs every coherence step
    raise SystemExit(main())
