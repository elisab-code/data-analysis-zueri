"""Tests for src/topics/states.py and the state patterns in the config."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.topics.states import marker_sample, state_markers, topic_states

PATTERNS = load_config()["states"]


@pytest.mark.parametrize(
    ("text", "state"),
    [
        ("velo stehen seit 3 woche", "duration"),
        ("seit mehrere monat", "duration"),
        ("seit ca. 2 jahr", "duration"),
        ("lampe immer noch defekt", "duration"),
        ("abfall immer wieder", "repetition"),
        ("schon wieder graffiti", "repetition"),
        ("regelmässig abfall", "repetition"),
        ("sehr gefährlich kreuzung", "danger"),
        ("unfallgefahr schulweg", "danger"),
        ("gefährden kind", "danger"),
    ],
)
def test_state_is_found(text, state):
    assert state_markers([text], PATTERNS).loc[0, state]


@pytest.mark.parametrize(
    ("text", "state"),
    [
        ("lampe defekt", "duration"),
        ("seit gestern", "duration"),  # no time unit: not counted as duration
        ("wieder voll", "repetition"),  # "wieder" alone is too vague
        ("gefahrlos queren", "danger"),
        ("sicherheitslinie fehlen", "danger"),  # a road marking, not a danger
    ],
)
def test_state_is_not_found(text, state):
    assert not state_markers([text], PATTERNS).loc[0, state]


def test_state_markers_shape():
    markers = state_markers(["abfall", "", "seit 2 woche immer wieder"], PATTERNS)
    assert list(markers.columns) == list(PATTERNS)
    assert len(markers) == 3
    assert markers.dtypes.eq(bool).all()
    assert not markers.loc[1].any()  # empty text


def test_topic_states_gives_share_per_topic():
    markers = state_markers(["seit 2 woche", "abfall", "abfall", "gefährlich"], PATTERNS)
    shares = topic_states(np.array([0, 0, 1, -1]), markers).set_index("topic")
    assert shares.loc[0, "duration"] == pytest.approx(0.5)
    assert shares.loc[1, "duration"] == 0
    assert shares.loc[-1, "danger"] == 1


def test_marker_sample_draws_only_reports_with_the_state():
    reports = pd.DataFrame(
        {
            "service_request_id": [1, 2, 3, 4],
            "text_strong": ["lampe seit 3 woche", "abfall", "gefährlich loch", "immer wieder abfall"],
            "text_light": ["Lampe seit 3 Wochen", "Abfall", "Gefährliches Loch", "Immer wieder Abfall"],
        }
    )
    patterns = {"duration": [r"\bseit \d+ woche\b"], "danger": [r"\bgefährlich\w*"]}
    sample = marker_sample(reports, patterns, n=5, seed=0)
    assert list(sample["state"]) == ["duration", "danger"]
    assert list(sample["service_request_id"]) == [1, 3]
    assert list(sample["match"]) == ["seit 3 woche", "gefährlich"]
    assert (sample["correct"] == "").all()
