"""Tests for src/evaluation/overview.py (named and grouped topic overview)."""

import pandas as pd
import pytest

from src.evaluation.overview import (
    NO_TOPIC_NAME,
    build_overview,
    group_shares,
    method_crosstab,
    name_topics,
    percent,
    plot_groups,
    to_markdown,
)
from src.topics.nmf import NO_TOPIC


def topic_table(topics, shares):
    return pd.DataFrame(
        {
            "topic": topics,
            "reports": [int(1000 * s) for s in shares],
            "share": shares,
            "words": [f"word{t}, other{t}" for t in topics],
            "duration": 0.1,
            "repetition": 0.05,
            "danger": 0.0,
        }
    )


@pytest.fixture
def overview_cfg():
    return {
        "k": 3,
        "last_groups": ["gemischt"],
        "nmf": {
            0: {"name": "Abfall", "group": "Abfall"},
            1: {"name": "Illegale Entsorgung", "group": "Abfall"},
            2: {"name": "Gemischt", "group": "gemischt"},
        },
        "kmeans": {
            0: {"name": "Wasser", "group": "Wasser"},
            1: {"name": "Abfall", "group": "Abfall"},
            2: {"name": "Gemischt", "group": "gemischt"},
        },
    }


@pytest.fixture
def tables():
    return {
        "nmf": topic_table([0, 1, 2, NO_TOPIC], [0.1, 0.05, 0.25, 0.6]),
        "kmeans": topic_table([0, 1, 2], [0.3, 0.2, 0.5]),
    }


def test_name_topics_rejects_names_for_other_topics(tables):
    with pytest.raises(ValueError):
        name_topics(tables["kmeans"], {0: {"name": "a", "group": "a"}})


def test_overview_orders_groups_by_share_and_mixed_last(tables, overview_cfg):
    overview = build_overview(tables, overview_cfg)
    nmf = overview[overview["method"] == "NMF"]
    # Abfall (0.15) before gemischt (0.25), because gemischt is listed in last_groups
    assert list(nmf["group"]) == ["Abfall", "Abfall", "gemischt", NO_TOPIC_NAME]
    assert list(nmf["name"][:2]) == ["Abfall", "Illegale Entsorgung"]


def test_group_shares_sum_topics_and_fill_missing_groups(tables, overview_cfg):
    shares = group_shares(build_overview(tables, overview_cfg), overview_cfg["last_groups"])
    assert list(shares.index) == ["Wasser", "Abfall", "gemischt", NO_TOPIC_NAME]
    assert shares.loc["Abfall", "NMF"] == pytest.approx(0.15)
    assert shares.loc["Wasser", "NMF"] == 0.0


def test_markdown_shows_group_share_once(tables, overview_cfg):
    text = to_markdown(build_overview(tables, overview_cfg))
    assert text.count("**Abfall** (15,0 %)") == 1
    assert "| Illegale Entsorgung | 5,0 % |" in text


def test_percent_uses_german_format():
    assert percent(0.126) == "12,6 %"
    assert percent(0.09, 0) == "9 %"


def test_plot_groups_writes_file(tmp_path, tables, overview_cfg):
    path = tmp_path / "groups.png"
    plot_groups(group_shares(build_overview(tables, overview_cfg), overview_cfg["last_groups"]), path)
    assert path.stat().st_size > 0


def test_method_crosstab_rows_sum_to_one_and_follow_overview_order(tables, overview_cfg):
    overview = build_overview(tables, overview_cfg)
    assignments = pd.DataFrame({"nmf_topic": [0, 0, 1, NO_TOPIC], "kmeans_topic": [1, 1, 0, 2]})
    table = method_crosstab(assignments, overview)
    assert list(table.index) == list(overview.loc[overview["method"] == "NMF", "name"])
    assert table.loc["Abfall", "Abfall"] == 1.0
    assert table.loc[NO_TOPIC_NAME].sum() == pytest.approx(1.0)
    # NMF topic 2 has no report here: row of zeros instead of a missing row
    assert table.loc["Gemischt"].sum() == 0.0
