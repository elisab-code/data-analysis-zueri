"""Topic overview: named topics with their top keywords, grouped into higher-level topics.

Run from the project root after the topic pipeline:
    python -m src.evaluation.overview

Reads the topic tables results/tables/{nmf,kmeans}_topics_k<k>.csv and the
topic names from the config (section "overview"). No model is fitted again.
Writes:
    results/tables/topic_overview_k<k>.csv   one row per topic, both methods
    results/tables/topic_overview_k<k>.md    the same as Markdown tables (README, report)
    results/figures/topic_groups_k<k>.png    share of reports per group, both methods
    results/tables/nmf_vs_kmeans_k<k>.csv     where the reports of each NMF topic end up in KMeans
    results/figures/nmf_vs_kmeans_k<k>.png    the same as a heatmap
The comparison also reads the topic of every report (results/cache/topics.parquet).
"""

import argparse
import logging
import textwrap

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config, project_path
from src.evaluation.k_scan import COLORS
from src.topics.nmf import NO_TOPIC

logger = logging.getLogger(__name__)

METHODS = {"nmf": "NMF", "kmeans": "KMeans"}
NO_TOPIC_NAME = "kein eindeutiges Thema"
STATES = ["duration", "repetition", "danger"]


def name_topics(table: pd.DataFrame, names: dict) -> pd.DataFrame:
    """Add the name and group of every topic from the config.

    Reports without a clear topic (NO_TOPIC) get their own group. Raises an
    error if the config names a different set of topics than the table holds,
    for example after the topics were extracted again with another k.
    """
    names = {int(topic): entry for topic, entry in names.items()}
    topics = set(table.loc[table["topic"] != NO_TOPIC, "topic"])
    if topics != set(names):
        raise ValueError(f"topic names in the config {sorted(names)} do not match the table {sorted(topics)}")

    named = table.copy()
    named["name"] = [names[t]["name"] if t != NO_TOPIC else NO_TOPIC_NAME for t in named["topic"]]
    named["group"] = [names[t]["group"] if t != NO_TOPIC else NO_TOPIC_NAME for t in named["topic"]]
    return named


def order_topics(named: pd.DataFrame, last_groups: list[str]) -> pd.DataFrame:
    """Sort groups by their share (largest first), topics within a group as well.

    The groups in last_groups and the reports without a clear topic come last.
    """
    group_share = named.groupby("group")["share"].transform("sum")
    tail = [*last_groups, NO_TOPIC_NAME]
    rank = named["group"].map({group: i + 1 for i, group in enumerate(tail)}).fillna(0)
    ordered = named.assign(_rank=rank, _group_share=group_share)
    ordered = ordered.sort_values(["_rank", "_group_share", "group", "share"], ascending=[True, False, True, False])
    return ordered.drop(columns=["_rank", "_group_share"]).reset_index(drop=True)


def build_overview(tables: dict[str, pd.DataFrame], overview_cfg: dict) -> pd.DataFrame:
    """One table with the named and ordered topics of both methods."""
    parts = []
    for method, label in METHODS.items():
        named = order_topics(name_topics(tables[method], overview_cfg[method]), overview_cfg["last_groups"])
        parts.append(named.assign(method=label))
    columns = ["method", "group", "name", "topic", "reports", "share", "words", *STATES]
    return pd.concat(parts, ignore_index=True)[columns]


def group_shares(overview: pd.DataFrame, last_groups: list[str]) -> pd.DataFrame:
    """Share of reports per group (rows) and method (columns), 0 where a method lacks the group.

    Sorted by the larger share of the two methods, the groups in last_groups
    and the reports without a clear topic last.
    """
    shares = overview.pivot_table(index="group", columns="method", values="share", aggfunc="sum", fill_value=0.0)
    shares = shares[list(METHODS.values())]
    tail = [group for group in [*last_groups, NO_TOPIC_NAME] if group in shares.index]
    head = shares.drop(index=tail).max(axis=1).sort_values(ascending=False, kind="stable").index
    return shares.reindex([*head, *tail])


def percent(value: float, decimals: int = 1) -> str:
    """German number format: 0.126 -> "12,6 %"."""
    return f"{100 * value:.{decimals}f} %".replace(".", ",")


def to_markdown(overview: pd.DataFrame) -> str:
    """Markdown tables, one per method, the group name and group share on the first row of a group."""
    lines = []
    for label in METHODS.values():
        part = overview[overview["method"] == label]
        lines += [
            f"### {label}",
            "",
            "| Oberthema | Thema | Anteil | Top-10-Keywords | Dauer / Wiederholung / Gefahr |",
            "|---|---|---|---|---|",
        ]
        previous = None
        for row in part.itertuples():
            if row.group != previous:
                group_share = part.loc[part["group"] == row.group, "share"].sum()
                group_cell = f"**{row.group}** ({percent(group_share)})"
            else:
                group_cell = ""
            previous = row.group
            states = " / ".join(percent(getattr(row, s), 0) for s in STATES)
            words = "–" if row.topic == NO_TOPIC else row.words
            lines.append(f"| {group_cell} | {row.name} | {percent(row.share)} | {words} | {states} |")
        lines.append("")
    return "\n".join(lines)


def plot_groups(shares: pd.DataFrame, path) -> None:
    """Share of reports per group: one panel per method, same group order and axis.

    The reports without a clear topic are not drawn as a bar, their share is
    given in the panel title instead. Otherwise this one bar (58 % for NMF)
    sets the scale and all topics look small. A group that a method does not
    find is marked with "–".
    """
    unassigned = shares.loc[NO_TOPIC_NAME] if NO_TOPIC_NAME in shares.index else None
    shown = shares.drop(index=NO_TOPIC_NAME, errors="ignore")
    positions = range(len(shown))
    limit = shown.to_numpy().max() * 1.25  # room for the value labels

    fig, axes = plt.subplots(1, len(shown.columns), figsize=(10, 0.42 * len(shown) + 1.4), sharey=True)
    for ax, method in zip(axes, shown.columns):
        values = shown[method]
        bars = ax.barh(list(positions), values, height=0.6, color=COLORS[method])
        labels = [percent(v) if v > 0 else "–" for v in values]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8, color="#444444")
        title = method
        if unassigned is not None and unassigned[method] > 0:
            title += f"\n({percent(unassigned[method], 0)} ohne eindeutiges Thema, nicht dargestellt)"
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlim(0, limit)
        ax.xaxis.set_major_formatter(lambda x, _: percent(x, 0))
        ax.set_xlabel("Anteil der Meldungen")
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(list(positions), shown.index)
    axes[0].invert_yaxis()  # largest group on top (shared by both panels)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def method_crosstab(assignments: pd.DataFrame, overview: pd.DataFrame) -> pd.DataFrame:
    """Share of the reports of each NMF topic (rows) that fall into each KMeans cluster (columns).

    Rows and columns are labelled with the topic names and ordered as in the overview.
    Each row sums to 1.
    """
    names = {
        label: dict(zip(part["topic"], part["name"]))
        for label, part in overview.groupby("method", sort=False)
    }
    table = pd.crosstab(
        assignments["nmf_topic"].map(names["NMF"]),
        assignments["kmeans_topic"].map(names["KMeans"]),
        normalize="index",
    )
    rows = list(overview.loc[overview["method"] == "NMF", "name"])
    columns = list(overview.loc[overview["method"] == "KMeans", "name"])
    return table.reindex(index=rows, columns=columns, fill_value=0.0)


def plot_crosstab(table: pd.DataFrame, path, xlabel: str = "KMeans-Cluster", ylabel: str = "NMF-Thema") -> None:
    """Heatmap of a row-normalized table, darker = larger share, values as labels."""
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (row, column), value in pd.DataFrame(table.to_numpy()).stack().items():
        if value == 0:
            continue  # no report at all: empty cell
        # Small shares would round to "0 %", which looks like no report at all
        label = "<0,5 %" if value < 0.005 else percent(value, 0)
        color = "white" if value > 0.5 else "#333333"
        ax.text(column, row, label, ha="center", va="center", fontsize=8, color=color)
    # wrap long names without rotation, break category names like "Abfall/Sammelstelle" after the slash
    columns = [
        textwrap.fill(str(name).replace("/", "/ "), 13, break_long_words=False).replace("/ ", "/")
        for name in table.columns
    ]
    ax.set_xticks(range(len(columns)), columns, fontsize=8.5, linespacing=1.1)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    rows = [textwrap.fill(str(name), 32) for name in table.index]  # long row names in two lines
    ax.set_yticks(range(len(rows)), rows, fontsize=9, linespacing=1.1)
    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # fixed margins instead of tight_layout, so that heatmaps of the same size look alike.
    # The top margin grows with the number of lines in the column names.
    lines = max(label.count("\n") + 1 for label in columns)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.93 - 0.03 * lines, bottom=0.02)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_overview(cfg: dict) -> pd.DataFrame:
    """Read the topic tables of k = overview.k and add names and groups from the config."""
    k = cfg["overview"]["k"]
    tables_dir = project_path(cfg["results"]["tables_dir"])
    tables = {
        method: pd.read_csv(tables_dir / f"{method}_topics_k{k}.csv", encoding="utf-8") for method in METHODS
    }
    return build_overview(tables, cfg["overview"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)

    cfg = load_config()
    overview_cfg = cfg["overview"]
    k = overview_cfg["k"]
    tables_dir = project_path(cfg["results"]["tables_dir"])
    overview = load_overview(cfg)
    overview.to_csv(tables_dir / f"topic_overview_k{k}.csv", index=False, encoding="utf-8", lineterminator="\n")
    (tables_dir / f"topic_overview_k{k}.md").write_text(to_markdown(overview), encoding="utf-8", newline="\n")

    figures_dir = project_path(cfg["results"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_groups(group_shares(overview, overview_cfg["last_groups"]), figures_dir / f"topic_groups_k{k}.png")

    assignments = pd.read_parquet(project_path(cfg["results"]["assignments_file"]))
    comparison = method_crosstab(assignments, overview)
    comparison.to_csv(tables_dir / f"nmf_vs_kmeans_k{k}.csv", encoding="utf-8", lineterminator="\n")
    plot_crosstab(comparison, figures_dir / f"nmf_vs_kmeans_k{k}.png")
    logger.info("Saved topic overview (k=%d) to %s and %s", k, tables_dir, figures_dir)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
