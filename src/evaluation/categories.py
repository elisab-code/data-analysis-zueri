"""Topics compared with the categories of the administration (service_code).

Run from the project root after the topic pipeline:
    python -m src.evaluation.categories

The categories follow the responsibilities in the administration, the topics
follow the words or the meaning of the reports. The comparison shows how far
they agree and which topics cut across several categories.
Writes:
    results/tables/topics_vs_categories_<method>_k<k>.csv   share of each topic's reports per category, main category
    results/figures/topics_vs_categories_<method>_k<k>.png  the same as a heatmap
    results/tables/category_agreement_k<k>.csv            number of reports, NMI and ARI per method
"""

import argparse
import logging

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.config import load_config, project_path
from src.evaluation.overview import METHODS, load_overview, plot_crosstab
from src.topics.nmf import NO_TOPIC

logger = logging.getLogger(__name__)


def with_categories(assignments: pd.DataFrame, reports: pd.DataFrame) -> pd.DataFrame:
    """Topic assignments of every report together with its category (joined on the report id)."""
    return assignments.merge(
        reports[["service_request_id", "service_code"]], on="service_request_id", how="inner", validate="1:1"
    )


def topic_category_table(topics: pd.Series, categories: pd.Series, topic_order: list, category_order: list) -> pd.DataFrame:
    """Share of the reports of each topic (rows) that fall into each category (columns).

    Each row sums to 1. Rows and columns follow the given order.
    """
    table = pd.crosstab(topics, categories, normalize="index")
    return table.reindex(index=topic_order, columns=category_order, fill_value=0.0)


def agreement(topics: pd.Series, categories: pd.Series) -> dict:
    """How far the topics agree with the categories.

    NMI (normalized mutual information): 1 = the topic tells the category exactly,
    0 = no relation. ARI: 1 = same grouping, 0 = agreement by chance. Both ignore
    the names and numbers of the topics. For NMF only reports with a clear topic
    are compared, because "no clear topic" is not a topic.

    NMI as in Strehl and Ghosh (2002), who prefer normalizing the mutual
    information by the geometric mean of the two entropies. scikit-learn uses
    the arithmetic mean by default, a variant also named in the paper. ARI as
    in Hubert and Arabie (1985).
    """
    return {
        "reports": len(topics),
        "nmi": normalized_mutual_info_score(categories, topics),
        "ari": adjusted_rand_score(categories, topics),
    }


def main_category(table: pd.DataFrame) -> pd.DataFrame:
    """Per topic: the category with most of its reports and the share of its reports there.

    A low share means that the topic cuts across several categories.
    """
    return pd.DataFrame({"main_category": table.idxmax(axis=1), "main_share": table.max(axis=1)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)

    cfg = load_config()
    k = cfg["overview"]["k"]
    overview = load_overview(cfg)
    assignments = pd.read_parquet(project_path(cfg["results"]["assignments_file"]))
    reports = pd.read_parquet(project_path(cfg["data"]["processed_file"]))
    data = with_categories(assignments, reports)
    category_order = list(data["service_code"].value_counts().index)  # largest category first

    tables_dir = project_path(cfg["results"]["tables_dir"])
    figures_dir = project_path(cfg["results"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, label in METHODS.items():
        part = overview[overview["method"] == label]
        names = dict(zip(part["topic"], part["name"]))
        topics = data[f"{method}_topic"]

        table = topic_category_table(topics.map(names), data["service_code"], list(part["name"]), category_order)
        table.join(main_category(table)).to_csv(
            tables_dir / f"topics_vs_categories_{method}_k{k}.csv", encoding="utf-8", lineterminator="\n"
        )
        ylabel = "NMF-Thema" if method == "nmf" else "KMeans-Cluster"
        plot_crosstab(table, figures_dir / f"topics_vs_categories_{method}_k{k}.png", "Kategorie (service_code)", ylabel)

        clear = topics != NO_TOPIC
        rows.append({"method": label, **agreement(topics[clear], data.loc[clear, "service_code"])})

    result = pd.DataFrame(rows)
    result.to_csv(tables_dir / f"category_agreement_k{k}.csv", index=False, encoding="utf-8", lineterminator="\n")
    logger.info("Agreement with the categories:\n%s", result.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
