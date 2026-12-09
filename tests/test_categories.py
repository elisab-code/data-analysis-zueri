"""Tests for src/evaluation/categories.py (topics compared with service_code)."""

import pandas as pd
import pytest

from src.evaluation.categories import agreement, main_category, topic_category_table, with_categories


def test_with_categories_joins_on_report_id():
    assignments = pd.DataFrame({"service_request_id": [1, 2, 3], "nmf_topic": [0, 1, -1]})
    reports = pd.DataFrame({"service_request_id": [3, 1, 2], "service_code": ["c", "a", "b"], "detail": ["x", "y", "z"]})

    data = with_categories(assignments, reports)

    assert list(data.columns) == ["service_request_id", "nmf_topic", "service_code"]
    assert dict(zip(data["service_request_id"], data["service_code"])) == {1: "a", 2: "b", 3: "c"}


def test_with_categories_rejects_duplicate_ids():
    assignments = pd.DataFrame({"service_request_id": [1, 2], "nmf_topic": [0, 1]})
    reports = pd.DataFrame({"service_request_id": [1, 1, 2], "service_code": ["a", "b", "c"]})

    with pytest.raises(pd.errors.MergeError):
        with_categories(assignments, reports)


def test_topic_category_table_rows_sum_to_one_and_follow_order():
    topics = pd.Series(["A", "A", "A", "B", "B"])
    categories = pd.Series(["x", "x", "y", "y", "y"])

    table = topic_category_table(topics, categories, ["B", "A"], ["y", "x", "z"])

    assert list(table.index) == ["B", "A"]
    assert list(table.columns) == ["y", "x", "z"]
    assert table.loc["A", "x"] == pytest.approx(2 / 3)
    assert table.loc["B", "x"] == 0.0
    assert (table["z"] == 0.0).all()  # category without reports is filled with 0
    assert table.sum(axis=1).tolist() == pytest.approx([1.0, 1.0])


def test_agreement_is_one_for_renamed_categories_and_low_for_unrelated():
    categories = pd.Series(["x", "x", "y", "y", "z", "z"])
    same = agreement(pd.Series([2, 2, 0, 0, 1, 1]), categories)  # same grouping, other labels
    unrelated = agreement(pd.Series([0, 1, 0, 1, 0, 1]), categories)

    assert same["reports"] == 6
    assert same["nmi"] == pytest.approx(1.0)
    assert same["ari"] == pytest.approx(1.0)
    assert unrelated["nmi"] == pytest.approx(0.0, abs=1e-9)
    assert unrelated["ari"] < 0.1


def test_main_category_picks_largest_share():
    table = pd.DataFrame({"x": [0.9, 0.3], "y": [0.1, 0.7]}, index=["A", "B"])

    result = main_category(table)

    assert result.loc["A", "main_category"] == "x"
    assert result.loc["B", "main_category"] == "y"
    assert result.loc["B", "main_share"] == pytest.approx(0.7)
