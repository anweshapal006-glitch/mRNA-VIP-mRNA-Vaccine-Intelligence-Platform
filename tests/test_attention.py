"""Automated tests for Week 2 (Module 2: mRNA sequence self-attention engine)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.attention import (
    DEFAULT_SEED,
    EDUCATIONAL_NOTICE,
    EMBED_DIM,
    compute_qkv,
    encode_sequence,
    plot_attention,
    run_week2_pipeline,
    self_attention,
    validate_sequence,
)


@pytest.mark.parametrize(
    "seq",
    [
        "ACGUA",
        "ACGUACGUACGGCUA",
        "A" * 50,
        ("ACGU" * 12) + "AC",
    ],
)
def test_valid_sequences_encode_expected_shape(seq: str):
    assert validate_sequence(seq) == seq
    X = encode_sequence(seq, embed_dim=EMBED_DIM, seed=DEFAULT_SEED)
    assert X.shape == (len(seq), EMBED_DIM)
    assert np.all(np.isfinite(X))


@pytest.mark.parametrize(
    "bad_seq",
    [
        "ACGXA",
        "ACGTA",
        "acgua",
        "ACGU ",
        "12345",
    ],
)
def test_invalid_characters_rejected(bad_seq: str):
    with pytest.raises(ValueError, match="Invalid nucleotide character"):
        validate_sequence(bad_seq)
    with pytest.raises(ValueError, match="Invalid nucleotide character"):
        encode_sequence(bad_seq)


@pytest.mark.parametrize(
    "bad_len_seq",
    [
        "",
        "ACGU",
        "A" * 51,
    ],
)
def test_sequence_length_boundaries_enforced(bad_len_seq: str):
    with pytest.raises(ValueError, match="Sequence length must be between 5 and 50"):
        validate_sequence(bad_len_seq)
    with pytest.raises(ValueError, match="Sequence length must be between 5 and 50"):
        encode_sequence(bad_len_seq)


def test_non_string_sequence_rejected():
    with pytest.raises(TypeError):
        validate_sequence(["A", "C", "G", "U", "A"])  # type: ignore[arg-type]


def test_qkv_and_attention_dimensions_and_row_sums():
    seq = "ACGUACGUACGGCUA"
    d_k = 4
    X = encode_sequence(seq, embed_dim=EMBED_DIM, seed=DEFAULT_SEED)
    Q, K, V = compute_qkv(X, d_k=d_k, seed=DEFAULT_SEED)

    assert Q.shape == (15, d_k)
    assert K.shape == (15, d_k)
    assert V.shape == (15, d_k)

    details = self_attention(X, d_k=d_k, seed=DEFAULT_SEED, return_details=True)
    assert isinstance(details, dict)
    weights = details["attention_weights"]
    output = details["output"]

    assert weights.shape == (15, 15)
    assert output.shape == (15, d_k)
    assert np.all(np.isfinite(weights))
    assert np.all((weights >= 0.0) & (weights <= 1.0))
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    assert "educational" in details["educational_notice"].lower()
    assert "not a trained biological model" in EDUCATIONAL_NOTICE.lower()


def test_fixed_seed_reproducibility():
    seq = "UGCAUGCAUG"
    X1 = encode_sequence(seq, embed_dim=8, seed=42)
    X2 = encode_sequence(seq, embed_dim=8, seed=42)
    assert np.array_equal(X1, X2)

    w1, o1 = self_attention(X1, d_k=8, seed=42)
    w2, o2 = self_attention(X2, d_k=8, seed=42)
    assert np.array_equal(w1, w2)
    assert np.array_equal(o1, o2)


def test_plot_and_pipeline_artifacts(tmp_path):
    heatmap_file = tmp_path / "attention_heatmap.png"
    npz_file = tmp_path / "attention_outputs.npz"

    res = run_week2_pipeline(
        sequence="ACGUA",
        heatmap_path=heatmap_file,
        artifacts_path=npz_file,
    )
    assert heatmap_file.exists()
    assert npz_file.exists()

    with Image.open(heatmap_file) as img:
        assert img.size[0] > 0 and img.size[1] > 0

    loaded = np.load(npz_file)
    assert str(loaded["sequence"]) == "ACGUA"
    assert loaded["attention_weights"].shape == (5, 5)
    assert np.allclose(loaded["attention_weights"].sum(axis=1), 1.0, atol=1e-6)
    assert np.array_equal(loaded["output"], res["output"])

    with pytest.raises(ValueError, match="Expected attention_weights shape"):
        plot_attention(np.ones((4, 4)), "ACGUA", tmp_path / "bad.png")
