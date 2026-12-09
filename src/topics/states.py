"""State markers: how a report describes its problem, independent of the object.

Topics describe what a report is about (the object, e.g. a lamp or waste).
State markers describe how the problem is described: for how long it has
existed (duration), whether it happens again (repetition), whether it is
dangerous (danger). Crossed with the topics they show, for example, which
objects are often reported "seit Wochen".
"""

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd


def compile_states(patterns: dict[str, list[str]]) -> dict[str, re.Pattern]:
    """One regular expression per state that matches if any of its patterns matches."""
    return {state: re.compile("|".join(f"(?:{p})" for p in parts)) for state, parts in patterns.items()}


def state_markers(texts: Sequence[str], patterns: dict[str, list[str]]) -> pd.DataFrame:
    """One boolean column per state and one row per text: True if the state occurs.

    A text can have several states or none. `texts` are the strongly cleaned
    texts (lowercase lemmas), so "seit 3 Wochen" is matched as "seit 3 woche".
    """
    texts = pd.Series(list(texts), dtype="string")
    return pd.DataFrame(
        {state: texts.str.contains(regex).to_numpy(dtype=bool) for state, regex in compile_states(patterns).items()}
    )


def topic_states(labels: np.ndarray, markers: pd.DataFrame) -> pd.DataFrame:
    """Share of the reports of each topic that have each state (one row per topic).

    Example: duration 0.30 for a topic means that 30 % of its reports describe
    a problem that has existed for some time.
    """
    return markers.groupby(np.asarray(labels)).mean().rename_axis("topic").reset_index()


def marker_sample(reports: pd.DataFrame, patterns: dict[str, list[str]], n: int, seed: int) -> pd.DataFrame:
    """Random sample of n reports per state among the reports that have the state.

    Used to check by hand how often a match really describes the state
    (precision). Columns: service_request_id, state, match (the matched part of
    the strongly cleaned text), text (lightly cleaned text, for reading) and an
    empty column "correct" to fill in. A report can appear once per state.
    """
    parts = []
    for state, regex in compile_states(patterns).items():
        hits = reports[reports["text_strong"].str.contains(regex, na=False)]
        drawn = hits.sample(n=min(n, len(hits)), random_state=seed)
        parts.append(
            pd.DataFrame(
                {
                    "service_request_id": drawn["service_request_id"].to_numpy(),
                    "state": state,
                    "match": [regex.search(text).group(0) for text in drawn["text_strong"]],
                    "text": drawn["text_light"].to_numpy(),
                    "correct": "",
                }
            )
        )
    return pd.concat(parts, ignore_index=True)
