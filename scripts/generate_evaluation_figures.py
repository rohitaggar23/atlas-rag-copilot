#!/usr/bin/env python3
# ruff: noqa: E501,I001
"""Generate evaluation figures for Atlas RAG."""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


warnings.filterwarnings("ignore", category=FutureWarning, module="seaborn")

REPO = Path(__file__).resolve().parent.parent
RESULTS_FILE = REPO / "data" / "eval" / "latest_results_dev.json"
FIGURES_DIR = REPO / "outputs" / "evaluation_figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#172033",
    "muted": "#5F6C7B",
    "grid": "#D7DEE8",
    "green": "#2A9D8F",
    "blue": "#457B9D",
    "gold": "#E9A03B",
    "red": "#D45D5D",
    "violet": "#7B61A8",
    "teal": "#00A6A6",
    "paper": "#F7F9FC",
}


def load_results() -> tuple[pd.DataFrame, dict, dict]:
    data = json.loads(RESULTS_FILE.read_text(encoding="utf-8-sig"))
    retrieval = data["retrieval"]
    answers = data["answers"]

    ret = pd.DataFrame(retrieval["examples"])
    ans = pd.DataFrame(answers["examples"])
    ans = ans.drop(columns=["query"])
    df = pd.concat([ret, ans], axis=1)
    df["retrieval_hit"] = df["recall@k"] > 0
    df["query_words"] = df["query"].map(lambda q: len(re.findall(r"\w+", q)))
    df["rank"] = df["mrr@k"].map(mrr_to_rank)
    return df, retrieval, answers


def mrr_to_rank(value: float) -> str:
    if value <= 0:
        return "Miss"
    rank = round(1 / value)
    return f"Rank {rank}" if 1 <= rank <= 5 else "Hit"


def add_title(fig: plt.Figure, title: str, subtitle: str | None = None) -> None:
    fig.text(0.05, 0.96, title, fontsize=20, fontweight="bold", color=COLORS["ink"])
    if subtitle:
        fig.text(0.05, 0.925, subtitle, fontsize=10.5, color=COLORS["muted"])


def save(fig: plt.Figure, filename: str) -> None:
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(REPO)}")


def style_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(COLORS["grid"])
    ax.tick_params(colors=COLORS["muted"])
    ax.yaxis.label.set_color(COLORS["muted"])
    ax.xaxis.label.set_color(COLORS["muted"])
    ax.title.set_color(COLORS["ink"])
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8, alpha=0.65)


def fig_scorecard(df: pd.DataFrame, retrieval: dict, answers: dict) -> None:
    fig = plt.figure(figsize=(13, 7.2))
    fig.patch.set_facecolor("white")
    add_title(
        fig,
        "Atlas RAG Evaluation Snapshot",
        "2,000 SQuAD-style questions; hybrid retrieval at k=5 with cited extractive answers.",
    )

    cards = [
        ("Recall@5", retrieval["summary"]["recall@k"], "Relevant context found"),
        ("MRR@5", retrieval["summary"]["mrr@k"], "Relevant context ranked early"),
        ("NDCG@5", retrieval["summary"]["ndcg@k"], "Ranking quality"),
        ("Keyword Recall", answers["summary"]["keyword_recall"], "Answer coverage signal"),
        ("Groundedness", answers["summary"]["groundedness"], "Every answer cited context"),
        ("Avg Citations", answers["summary"]["avg_citation_count"] / 3, "Normalized to 3 citations"),
    ]

    card_y = [0.62, 0.38]
    for idx, (label, value, note) in enumerate(cards):
        row, col = divmod(idx, 3)
        ax = fig.add_axes([0.06 + col * 0.31, card_y[row], 0.26, 0.2])
        ax.set_axis_off()
        ax.add_patch(
            plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=COLORS["paper"], edgecolor=COLORS["grid"], linewidth=1.2)
        )
        display_value = f"{value:.1%}" if label != "Avg Citations" else f"{answers['summary']['avg_citation_count']:.2f}"
        ax.text(0.06, 0.68, display_value, fontsize=25, fontweight="bold", color=COLORS["ink"], transform=ax.transAxes)
        ax.text(0.06, 0.43, label, fontsize=12, fontweight="bold", color=COLORS["blue"], transform=ax.transAxes)
        ax.text(0.06, 0.18, note, fontsize=9.5, color=COLORS["muted"], transform=ax.transAxes)

    ax = fig.add_axes([0.08, 0.08, 0.84, 0.2])
    key_counts = {
        "Retrieved relevant context": int(df["retrieval_hit"].sum()),
        "Answers with keyword recall": int((df["keyword_recall"] > 0).sum()),
        "Perfect groundedness": int((df["groundedness"] >= 1).sum()),
    }
    bars = ax.barh(list(key_counts.keys()), list(key_counts.values()), color=[COLORS["green"], COLORS["gold"], COLORS["teal"]])
    ax.set_xlim(0, len(df))
    ax.set_xlabel("Questions")
    ax.set_title("Operational coverage across the evaluation set", loc="left", fontsize=13, pad=12)
    style_axis(ax)
    for bar in bars:
        value = int(bar.get_width())
        ax.text(value + 25, bar.get_y() + bar.get_height() / 2, f"{value:,} / {len(df):,}", va="center", color=COLORS["ink"], fontweight="bold")

    save(fig, "01_atlas_rag_eval_scorecard.png")


def fig_retrieval_rank_outcomes(df: pd.DataFrame) -> None:
    order = ["Rank 1", "Rank 2", "Rank 3", "Rank 4", "Rank 5", "Miss"]
    counts = df["rank"].value_counts().reindex(order, fill_value=0)
    colors = [COLORS["green"], "#57B7A9", "#82C8BE", COLORS["gold"], "#F2BC67", COLORS["red"]]

    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    add_title(fig, "Where The Relevant Context Lands", "MRR-derived rank distribution shows that most successful retrievals are first-position hits.")
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.4)
    ax.set_ylabel("Questions")
    ax.set_ylim(0, max(counts.values) * 1.18)
    style_axis(ax)
    for bar in bars:
        value = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, value + 18, f"{value:,}\n{value / len(df):.1%}", ha="center", va="bottom", color=COLORS["ink"], fontweight="bold")

    ax.text(
        0.64,
        0.78,
        f"{counts['Rank 1'] / len(df):.1%} rank-1 hit rate\n{(1 - counts['Miss'] / len(df)):.1%} recall@5",
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        color=COLORS["ink"],
        bbox={"boxstyle": "round,pad=0.55", "facecolor": COLORS["paper"], "edgecolor": COLORS["grid"]},
    )
    fig.subplots_adjust(top=0.82, left=0.08, right=0.96, bottom=0.12)
    save(fig, "02_retrieval_rank_outcomes.png")


def fig_metric_distributions(df: pd.DataFrame) -> None:
    metrics = [
        ("recall@k", "Recall@5"),
        ("mrr@k", "MRR@5"),
        ("ndcg@k", "NDCG@5"),
        ("keyword_recall", "Keyword Recall"),
        ("token_f1", "Token F1"),
    ]
    long_df = df[[m[0] for m in metrics]].rename(columns=dict(metrics)).melt(var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(12, 7))
    add_title(fig, "Metric Distributions Reveal The System Tradeoff", "Retrieval is strong; answer exact-match F1 is intentionally conservative while keyword recall remains useful.")
    sns.violinplot(
        data=long_df,
        x="Metric",
        y="Score",
        hue="Metric",
        inner=None,
        cut=0,
        palette=[COLORS["green"], COLORS["blue"], COLORS["teal"], COLORS["gold"], COLORS["violet"]],
        legend=False,
        ax=ax,
    )
    sns.boxplot(data=long_df, x="Metric", y="Score", width=0.18, showfliers=False, color="white", ax=ax, boxprops={"zorder": 3})
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    style_axis(ax)
    fig.subplots_adjust(top=0.82, left=0.08, right=0.97, bottom=0.12)
    save(fig, "03_metric_distributions.png")


def fig_query_length_sensitivity(df: pd.DataFrame) -> None:
    bins = [0, 6, 10, 14, math.inf]
    labels = ["1-6 words", "7-10 words", "11-14 words", "15+ words"]
    binned = df.assign(query_band=pd.cut(df["query_words"], bins=bins, labels=labels, include_lowest=True))
    grouped = binned.groupby("query_band", observed=True).agg(
        questions=("query", "count"),
        recall=("recall@k", "mean"),
        keyword_recall=("keyword_recall", "mean"),
        token_f1=("token_f1", "mean"),
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    add_title(fig, "Longer Questions Carry More Retrieval Signal", "Recall and answer coverage improve as questions provide more lexical anchors.")
    x = np.arange(len(grouped))
    width = 0.25
    for offset, metric, label, color in [
        (-width, "recall", "Recall@5", COLORS["green"]),
        (0, "keyword_recall", "Keyword Recall", COLORS["gold"]),
        (width, "token_f1", "Token F1", COLORS["violet"]),
    ]:
        ax.bar(x + offset, grouped[metric], width=width, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{idx}\n{int(row.questions)} q" for idx, row in grouped.iterrows()])
    ax.set_ylabel("Mean score")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    style_axis(ax)
    fig.subplots_adjust(top=0.82, left=0.08, right=0.96, bottom=0.15)
    save(fig, "04_query_length_sensitivity.png")


def fig_answer_quality_quadrants(df: pd.DataFrame) -> None:
    rng = np.random.default_rng(7)
    plot_df = df.copy()
    plot_df["x"] = np.clip(plot_df["keyword_recall"] + rng.normal(0, 0.011, len(plot_df)), 0, 1)
    plot_df["y"] = np.clip(plot_df["token_f1"] + rng.normal(0, 0.006, len(plot_df)), 0, 1)

    fig, ax = plt.subplots(figsize=(11, 7))
    add_title(fig, "Coverage vs Exactness In Generated Answers", "Most answers stay grounded; the gap between keyword coverage and token F1 highlights extractive-answer strictness.")
    sns.scatterplot(
        data=plot_df,
        x="x",
        y="y",
        hue="retrieval_hit",
        palette={True: COLORS["green"], False: COLORS["red"]},
        alpha=0.34,
        s=34,
        linewidth=0,
        ax=ax,
    )
    ax.axvline(0.5, color=COLORS["grid"], linewidth=1.2)
    ax.axhline(0.2, color=COLORS["grid"], linewidth=1.2)
    ax.text(0.58, 0.72, "High coverage\nhigher exactness", color=COLORS["ink"], fontsize=11, fontweight="bold")
    ax.text(0.58, 0.08, "High coverage\nlow exact-match F1", color=COLORS["ink"], fontsize=11, fontweight="bold")
    ax.set_xlabel("Keyword recall")
    ax.set_ylabel("Token F1")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 0.85)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles, labels=["Retrieval miss", "Retrieval hit"] if labels and labels[0] == "False" else labels, title="", frameon=False, loc="upper right")
    style_axis(ax)
    fig.subplots_adjust(top=0.82, left=0.08, right=0.96, bottom=0.12)
    save(fig, "05_answer_quality_quadrants.png")


def fig_context_concentration(df: pd.DataFrame) -> None:
    counts = Counter(doc for docs in df["top_documents"] for doc in docs)
    top = counts.most_common(18)
    labels = [doc.replace("parquet-squad-context-", "ctx-") for doc, _ in top]
    values = [value for _, value in top]
    cumulative = np.cumsum([value for _, value in counts.most_common()]) / sum(counts.values())

    fig, ax = plt.subplots(figsize=(13, 7))
    add_title(fig, "Retrieved Context Is Broad, With A Few Heavy Hitters", "Top retrieved contexts show corpus concentration while 265 unique contexts appear across the top-5 results.")
    bars = ax.bar(labels, values, color=COLORS["blue"])
    ax.set_ylabel("Top-5 appearances")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    style_axis(ax)
    ax2 = ax.twinx()
    ax2.plot(range(len(cumulative)), cumulative, color=COLORS["gold"], linewidth=2.4)
    ax2.set_ylim(0, 1.03)
    ax2.set_ylabel("Cumulative share of all retrieved slots", color=COLORS["gold"])
    ax2.tick_params(colors=COLORS["gold"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(COLORS["grid"])
    for bar in bars[:5]:
        value = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2, str(value), ha="center", va="bottom", fontsize=9, color=COLORS["ink"])
    fig.subplots_adjust(top=0.82, left=0.08, right=0.9, bottom=0.22)
    save(fig, "06_context_concentration_pareto.png")


def write_caption_sheet(df: pd.DataFrame, retrieval: dict, answers: dict) -> None:
    captions = [
        "# Atlas RAG Evaluation Figures",
        "",
        f"Generated from `{RESULTS_FILE.relative_to(REPO)}`.",
        "",
        "## Figure Captions",
        "",
        "- `01_atlas_rag_eval_scorecard.png`: Executive scorecard for the 2,000-question development evaluation.",
        "- `02_retrieval_rank_outcomes.png`: Retrieval rank placement, including rank-1 hits and miss segment.",
        "- `03_metric_distributions.png`: Distribution view for retrieval and answer metrics.",
        "- `04_query_length_sensitivity.png`: Query-length slices for retrieval and answer signal.",
        "- `05_answer_quality_quadrants.png`: Answer coverage vs exactness, split by retrieval hit status.",
        "- `06_context_concentration_pareto.png`: Retrieved-context concentration and cumulative coverage.",
        "",
        "## Summary",
        "",
        f"Atlas reached {retrieval['summary']['recall@k']:.1%} Recall@5 and {retrieval['summary']['mrr@k']:.1%} MRR@5 over {len(df):,} evaluation questions, with {answers['summary']['groundedness']:.0%} grounded answers and an average of {answers['summary']['avg_citation_count']:.2f} citations per response.",
    ]
    path = FIGURES_DIR / "README.md"
    path.write_text("\n".join(captions) + "\n", encoding="utf-8")
    print(f"saved {path.relative_to(REPO)}")


def main() -> None:
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    plt.rcParams.update(
        {
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 10,
            "figure.facecolor": "white",
        }
    )

    df, retrieval, answers = load_results()
    print(f"loaded {len(df):,} eval rows from {RESULTS_FILE.relative_to(REPO)}")
    fig_scorecard(df, retrieval, answers)
    fig_retrieval_rank_outcomes(df)
    fig_metric_distributions(df)
    fig_query_length_sensitivity(df)
    fig_answer_quality_quadrants(df)
    fig_context_concentration(df)
    write_caption_sheet(df, retrieval, answers)


if __name__ == "__main__":
    main()
