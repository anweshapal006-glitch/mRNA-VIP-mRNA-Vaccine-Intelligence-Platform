"""Module 5 — Three-Panel Evaluation Dashboard.

Generates outputs/figures/dashboard.png (>=150 DPI) directly from saved
artifacts produced by Modules 1-4:
  - Panel 1: Held-out test ROC curve & AUC (outputs/reports/ml_evaluation.json)
  - Panel 2: mRNA self-attention heatmap (outputs/reports/attention_outputs.npz)
  - Panel 3: Pipeline stage latency comparison (rag_evaluation.json + optional llm_latency.json)

Never uses hardcoded or fabricated placeholder values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_ML_EVAL_PATH = Path("outputs/reports/ml_evaluation.json")
DEFAULT_ATTENTION_PATH = Path("outputs/reports/attention_outputs.npz")
DEFAULT_RAG_EVAL_PATH = Path("outputs/reports/rag_evaluation.json")
DEFAULT_LLM_LATENCY_PATH = Path("outputs/reports/llm_latency.json")
DEFAULT_DASHBOARD_PATH = Path("outputs/figures/dashboard.png")


def build_dashboard(
    ml_eval_path: str | Path = DEFAULT_ML_EVAL_PATH,
    attention_path: str | Path = DEFAULT_ATTENTION_PATH,
    rag_eval_path: str | Path = DEFAULT_RAG_EVAL_PATH,
    llm_latency_path: str | Path | None = DEFAULT_LLM_LATENCY_PATH,
    save_path: str | Path = DEFAULT_DASHBOARD_PATH,
    dpi: int = 150,
) -> dict[str, Any]:
    """Load saved module outputs and render the 3-panel dashboard at >=150 DPI."""
    if dpi < 150:
        raise ValueError(f"Dashboard DPI must be >= 150, got {dpi}.")

    for req_path in (Path(ml_eval_path), Path(attention_path), Path(rag_eval_path)):
        if not req_path.exists():
            raise FileNotFoundError(f"Required upstream artifact missing: {req_path}")

    ml_data = json.loads(Path(ml_eval_path).read_text(encoding="utf-8"))
    roc = ml_data["roc_curve"]
    fpr = roc["fpr"]
    tpr = roc["tpr"]
    roc_auc = float(roc["auc"])
    selected_model = ml_data.get("selected_model", "ML Classifier")

    att_data = np.load(attention_path)
    attention_weights = att_data["attention_weights"]
    sequence = str(att_data["sequence"])

    rag_data = json.loads(Path(rag_eval_path).read_text(encoding="utf-8"))
    rag_latencies = rag_data["latencies_s"]

    latencies: dict[str, float] = {
        "RAG Index\nBuild": float(rag_latencies["index_build_latency_s"]),
        "RAG Query\n(Mean k=3)": float(rag_latencies["mean_query_latency_s"]),
    }
    if llm_latency_path is not None and Path(llm_latency_path).exists():
        llm_data = json.loads(Path(llm_latency_path).read_text(encoding="utf-8"))
        latencies["LLM Report\nGeneration"] = float(llm_data["llm_generation_latency_s"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    # Panel 1: ML ROC Curve (from actual held-out test predictions)
    axes[0].plot(fpr, tpr, lw=2, color="#1F3A5F", label=f"{selected_model}\n(AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    axes[0].set_title("Panel 1: Synthetic Risk Classifier ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Panel 2: mRNA Self-Attention Heatmap (from saved attention_outputs.npz)
    im = axes[1].imshow(attention_weights, cmap="viridis")
    axes[1].set_xticks(range(len(sequence)))
    axes[1].set_yticks(range(len(sequence)))
    axes[1].set_xticklabels(list(sequence), fontsize=8)
    axes[1].set_yticklabels(list(sequence), fontsize=8)
    axes[1].set_xlabel("Attending TO Position (Key)")
    axes[1].set_ylabel("Attending FROM Position (Query)")
    axes[1].set_title("Panel 2: mRNA Self-Attention Weights\n(Initialized Math Demo)")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Pipeline Stage Latency Comparison
    labels = list(latencies.keys())
    values = list(latencies.values())
    colors = ["#0F6E6E", "#2b8cbe", "#1F3A5F"][: len(labels)]
    bars = axes[2].bar(labels, values, color=colors)
    for bar, val in zip(bars, values):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values) * 0.02,
            f"{val:.4f}s",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[2].set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1.0)
    axes[2].set_title("Panel 3: Pipeline Stage Latency (Seconds)")
    axes[2].set_ylabel("Seconds")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(
        "mRNA-VIP — Educational AI Engineering Prototype Dashboard (Synthetic Data)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)

    return {
        "dashboard_path": str(out),
        "dpi": dpi,
        "roc_auc": roc_auc,
        "sequence": sequence,
        "latencies_s": latencies,
    }


if __name__ == "__main__":
    summary = build_dashboard()
    print(f"Saved 3-panel dashboard -> {summary['dashboard_path']} (DPI={summary['dpi']})")
    print(f"ROC-AUC: {summary['roc_auc']}, Latencies: {summary['latencies_s']}")
