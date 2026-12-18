"""Pydantic v2 schema and deterministic safety/grounding validators for Module 4.

EDUCATIONAL PROTOTYPE ONLY:
This schema intentionally excludes clinical eligibility decisions, clinical
dosage recommendations, and official FDA label claims. It separates synthetic
ML risk scores, retrieved educational guideline observations, and unsupported
information gaps.
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

MANDATORY_DISCLAIMER = (
    "Educational engineering prototype output using synthetic data and a course "
    "reference guide — NOT real clinical guidance, vaccine eligibility, or "
    "dosage recommendation."
)

FORBIDDEN_CLINICAL_PATTERNS = (
    r"\beligible for vaccine\b",
    r"\bineligible for vaccine\b",
    r"\brecommended dose\b",
    r"\bprescribe\b",
    r"\bclinical diagnosis\b",
    r"\bdiagnos(?:e|ed|ing)\b",
)


def mcg_to_mg(dose_mcg: float) -> float:
    """Convert micrograms (mcg) to milligrams (mg) for display traceability only."""
    if dose_mcg < 0:
        raise ValueError(f"dose_mcg must be non-negative, got {dose_mcg}.")
    return round(float(dose_mcg) / 1000.0, 6)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class EducationalSafetyReport(BaseModel):
    """Schema-validated, non-clinical educational safety summary."""

    Synthetic_Risk_Label: Literal["Low", "High"] = Field(
        ...,
        description="Synthetic ML classifier label ('Low' or 'High'), not a clinical diagnosis.",
    )
    Synthetic_Risk_Probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Synthetic ML predicted probability in [0.0, 1.0].",
    )
    Recorded_Dose_mcg: float = Field(
        ...,
        ge=0.0,
        description="Input recorded/candidate dose in micrograms (mcg); echoed, never recommended.",
    )
    Recorded_Dose_mg_Converted: float = Field(
        ...,
        ge=0.0,
        description="Mathematical display conversion (Recorded_Dose_mcg / 1000.0) in mg.",
    )
    Recorded_Biomarker_Level: Optional[float] = Field(
        default=None,
        description="Raw recorded biomarker value from input (no unit invented, no clinical classification).",
    )
    Secondary_Clinician_Review_Note: str = Field(
        ...,
        min_length=1,
        description="Notes whether retrieved guidelines mention secondary clinician review triggers.",
    )
    Guideline_Observations: list[str] = Field(
        ...,
        min_length=1,
        description="Factual observations grounded strictly in retrieved guideline excerpts.",
    )
    Retrieved_Evidence_Citations: list[str] = Field(
        ...,
        min_length=1,
        description="Verbatim substrings copied from the retrieved guideline chunks.",
    )
    Unknown_Or_Unsupported_Information: list[str] = Field(
        ...,
        min_length=1,
        description="Explicitly lists missing or unsupported information (e.g., no numeric biomarker cutoff).",
    )
    Evidence_Based_Summary: list[str] = Field(
        ...,
        min_length=1,
        description="Concise summary separating synthetic ML output, retrieved observations, and gaps.",
    )
    Disclaimer: str = Field(
        default=MANDATORY_DISCLAIMER,
        min_length=10,
        description="Mandatory non-clinical educational project disclaimer.",
    )

    @field_validator("Disclaimer")
    @classmethod
    def _disclaimer_must_be_non_clinical(cls, value: str) -> str:
        lower = value.lower()
        if "not" not in lower or ("clinical" not in lower and "medical" not in lower):
            raise ValueError(
                "Disclaimer must explicitly state this is not real clinical/medical guidance."
            )
        return value


def validate_report_grounding(
    report: EducationalSafetyReport,
    *,
    expected_dose_mcg: float,
    expected_biomarker: Optional[float],
    retrieved_chunks: list[str],
) -> None:
    """Run deterministic post-LLM checks for unit echo, citation grounding, and safety."""
    if abs(report.Recorded_Dose_mcg - float(expected_dose_mcg)) > 1e-6:
        raise ValueError(
            f"Recorded_Dose_mcg ({report.Recorded_Dose_mcg}) does not match "
            f"input ({expected_dose_mcg})."
        )

    expected_mg = mcg_to_mg(expected_dose_mcg)
    if abs(report.Recorded_Dose_mg_Converted - expected_mg) > 1e-6:
        raise ValueError(
            f"Recorded_Dose_mg_Converted ({report.Recorded_Dose_mg_Converted}) does not match "
            f"exact mcg->mg conversion ({expected_mg})."
        )

    if expected_biomarker is None:
        if report.Recorded_Biomarker_Level is not None:
            raise ValueError(
                "Recorded_Biomarker_Level must be None when input biomarker is missing."
            )
    else:
        if (
            report.Recorded_Biomarker_Level is None
            or abs(report.Recorded_Biomarker_Level - float(expected_biomarker)) > 1e-6
        ):
            raise ValueError(
                f"Recorded_Biomarker_Level ({report.Recorded_Biomarker_Level}) does not match "
                f"input ({expected_biomarker})."
            )

    normalized_corpus = _normalize_ws("\n".join(retrieved_chunks))
    for citation in report.Retrieved_Evidence_Citations:
        norm_cit = _normalize_ws(citation)
        if not norm_cit or norm_cit not in normalized_corpus:
            raise ValueError(
                f"Citation not found verbatim in retrieved guideline chunks: {citation!r}"
            )

    text_fields = " ".join(
        [
            report.Secondary_Clinician_Review_Note,
            *report.Guideline_Observations,
            *report.Evidence_Based_Summary,
        ]
    ).lower()
    for pattern in FORBIDDEN_CLINICAL_PATTERNS:
        if re.search(pattern, text_fields):
            raise ValueError(
                f"Report contains forbidden clinical prescription/eligibility language matching {pattern!r}."
            )
