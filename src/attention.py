"""mRNA Sequence Self-Attention Engine (Module 2).

EDUCATIONAL MATHEMATICAL DEMONSTRATION ONLY:
This module implements scaled dot-product self-attention from first principles
using PyTorch and NumPy with fixed-seed randomly initialized embeddings and
Q/K/V projection weights. It is NOT a trained biological sequence model and
must NEVER be interpreted as predicting vaccine effectiveness, immunogenicity,
or clinical safety.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VOCAB = ("A", "C", "G", "U")
MIN_SEQ_LEN = 5
MAX_SEQ_LEN = 50
EMBED_DIM = 8
DEFAULT_SEED = 42

EDUCATIONAL_NOTICE = (
    "Educational mathematical demonstration using fixed-seed initialized weights. "
    "Not a trained biological model or a predictor of vaccine effectiveness or safety."
)


def validate_sequence(sequence: str) -> str:
    """Validate that an mRNA sequence uses only {A, C, G, U} and length 5-50."""
    if not isinstance(sequence, str):
        raise TypeError(f"Sequence must be a string, got {type(sequence).__name__}.")

    seq_len = len(sequence)
    if seq_len < MIN_SEQ_LEN or seq_len > MAX_SEQ_LEN:
        raise ValueError(
            f"Sequence length must be between {MIN_SEQ_LEN} and {MAX_SEQ_LEN} bases "
            f"(got {seq_len})."
        )

    invalid_chars = sorted(set(sequence) - set(VOCAB))
    if invalid_chars:
        raise ValueError(
            f"Invalid nucleotide character(s) {invalid_chars!r}. "
            f"Allowed characters are strictly {list(VOCAB)}."
        )

    return sequence


def build_embedding_table(
    embed_dim: int = EMBED_DIM,
    seed: int = DEFAULT_SEED,
) -> dict[str, np.ndarray]:
    """Create a reproducible embedding vector lookup table for A, C, G, U."""
    if embed_dim <= 0:
        raise ValueError(f"embed_dim must be positive, got {embed_dim}.")

    gen = torch.Generator().manual_seed(seed)
    return {
        base: torch.randn(embed_dim, generator=gen, dtype=torch.float64).numpy()
        for base in VOCAB
    }


def encode_sequence(
    sequence: str,
    embed_dim: int = EMBED_DIM,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Validate an mRNA sequence and encode it into a (seq_len, embed_dim) matrix."""
    validated = validate_sequence(sequence)
    table = build_embedding_table(embed_dim=embed_dim, seed=seed)
    return np.stack([table[base] for base in validated], axis=0)


def compute_qkv(
    X: np.ndarray,
    d_k: int = EMBED_DIM,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project input matrix X (seq_len, embed_dim) into Q, K, and V matrices."""
    if X.ndim != 2:
        raise ValueError(f"Input X must be 2D (seq_len, embed_dim), got shape {X.shape}.")
    if d_k <= 0:
        raise ValueError(f"d_k must be positive, got {d_k}.")

    _, embed_dim = X.shape
    gen = torch.Generator().manual_seed(seed + 1)
    scale = 0.1

    W_q = torch.randn((embed_dim, d_k), generator=gen, dtype=torch.float64) * scale
    W_k = torch.randn((embed_dim, d_k), generator=gen, dtype=torch.float64) * scale
    W_v = torch.randn((embed_dim, d_k), generator=gen, dtype=torch.float64) * scale

    X_t = torch.tensor(X, dtype=torch.float64)
    Q_t = torch.matmul(X_t, W_q)
    K_t = torch.matmul(X_t, W_k)
    V_t = torch.matmul(X_t, W_v)

    return Q_t.numpy(), K_t.numpy(), V_t.numpy()


def self_attention(
    X: np.ndarray,
    d_k: int = EMBED_DIM,
    seed: int = DEFAULT_SEED,
    return_details: bool = False,
) -> tuple[np.ndarray, np.ndarray] | dict[str, Any]:
    """Compute scaled dot-product self-attention: softmax((Q @ K^T) / sqrt(d_k)) @ V."""
    if X.ndim != 2:
        raise ValueError(f"Input X must be 2D (seq_len, embed_dim), got shape {X.shape}.")
    seq_len, _ = X.shape
    if seq_len < MIN_SEQ_LEN or seq_len > MAX_SEQ_LEN:
        raise ValueError(
            f"Sequence rows in X must be between {MIN_SEQ_LEN} and {MAX_SEQ_LEN}, "
            f"got {seq_len}."
        )

    Q, K, V = compute_qkv(X, d_k=d_k, seed=seed)
    Q_t = torch.tensor(Q, dtype=torch.float64)
    K_t = torch.tensor(K, dtype=torch.float64)
    V_t = torch.tensor(V, dtype=torch.float64)

    scores_t = torch.matmul(Q_t, K_t.T) / math.sqrt(d_k)
    weights_t = torch.softmax(scores_t, dim=-1)
    output_t = torch.matmul(weights_t, V_t)

    attention_weights = weights_t.numpy()
    output = output_t.numpy()

    if not np.all(np.isfinite(attention_weights)):
        raise RuntimeError("Attention weights contain non-finite values.")
    if np.any(attention_weights < 0.0) or np.any(attention_weights > 1.0):
        raise RuntimeError("Attention weights fell outside [0, 1].")
    if not np.allclose(attention_weights.sum(axis=1), 1.0, atol=1e-6):
        raise RuntimeError("Attention weight rows do not sum to 1.0 within tolerance.")

    if return_details:
        return {
            "X": X,
            "Q": Q,
            "K": K,
            "V": V,
            "scores": scores_t.numpy(),
            "attention_weights": attention_weights,
            "output": output,
            "d_k": d_k,
            "seed": seed,
            "educational_notice": EDUCATIONAL_NOTICE,
        }

    return attention_weights, output


def plot_attention(
    attention_weights: np.ndarray,
    sequence: str,
    save_path: str | Path,
) -> None:
    """Render and save a position-labeled self-attention heatmap."""
    validated = validate_sequence(sequence)
    seq_len = len(validated)
    if attention_weights.shape != (seq_len, seq_len):
        raise ValueError(
            f"Expected attention_weights shape ({seq_len}, {seq_len}), "
            f"got {attention_weights.shape}."
        )

    labels = [f"{idx + 1}:{base}" for idx, base in enumerate(validated)]
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    im = ax.imshow(attention_weights, cmap="viridis")
    ax.set_xticks(range(seq_len))
    ax.set_yticks(range(seq_len))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Attending TO Sequence Position (Key)")
    ax.set_ylabel("Attending FROM Sequence Position (Query)")
    ax.set_title(
        "mRNA Sequence Scaled Dot-Product Self-Attention Weights\n"
        "(Educational Math Demo — Initialized Weights, Not a Trained Biological Model)",
        fontsize=10.5,
    )
    fig.colorbar(im, ax=ax, label="Attention Weight (Row Sums = 1.0)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_week2_pipeline(
    sequence: str = "ACGUACGUACGGCUA",
    embed_dim: int = EMBED_DIM,
    d_k: int = EMBED_DIM,
    seed: int = DEFAULT_SEED,
    heatmap_path: str | Path = "outputs/figures/attention_heatmap.png",
    artifacts_path: str | Path = "outputs/reports/attention_outputs.npz",
) -> dict[str, Any]:
    """Run Week 2 end-to-end encoding, attention computation, and artifact export."""
    X = encode_sequence(sequence, embed_dim=embed_dim, seed=seed)
    details = self_attention(X, d_k=d_k, seed=seed, return_details=True)
    assert isinstance(details, dict)

    plot_attention(details["attention_weights"], sequence, heatmap_path)

    npz_out = Path(artifacts_path)
    npz_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        npz_out,
        sequence=np.array(sequence),
        X=details["X"],
        Q=details["Q"],
        K=details["K"],
        V=details["V"],
        scores=details["scores"],
        attention_weights=details["attention_weights"],
        output=details["output"],
        d_k=np.array(d_k),
        seed=np.array(seed),
    )

    details["sequence"] = sequence
    details["heatmap_path"] = str(heatmap_path)
    details["artifacts_path"] = str(artifacts_path)
    return details


if __name__ == "__main__":
    result = run_week2_pipeline()
    weights = result["attention_weights"]
    print(result["educational_notice"])
    print(f"Sequence ({len(result['sequence'])} bases): {result['sequence']}")
    print(f"X shape: {result['X'].shape}, Q/K/V shape: {result['Q'].shape}")
    print(f"Attention weights shape: {weights.shape}")
    print(f"Output shape: {result['output'].shape}")
    print(f"Min row sum: {weights.sum(axis=1).min():.8f}, Max row sum: {weights.sum(axis=1).max():.8f}")
    print(f"Saved heatmap -> {result['heatmap_path']}")
