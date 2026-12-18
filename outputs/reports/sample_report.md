# Educational Safety Report (`sample_report`)

> **Disclaimer:** Educational engineering prototype output using synthetic data and a course reference guide — NOT real clinical guidance, vaccine eligibility, or dosage recommendation.

## Synthetic ML Risk Output (Module 1)
- **Synthetic Risk Label:** `High`
- **Synthetic Risk Probability:** `0.8646`

## Recorded Input Values (No Clinical Recommendation)
- **Recorded Dose:** `120.0` mcg (`0.12` mg display conversion)
- **Recorded Biomarker Level:** `6.2`
- **Secondary Clinician Review Note:** Guidelines indicate secondary clinician review is required for doses >100 µg, for patients with ≥2 pre‑existing conditions in age ≥65, for ≥3 pre‑existing conditions, and for elevated biomarker combined with high dose.

## Guideline Observations (Module 3)
- The recorded dose of 120 µg exceeds the 100 µg threshold that the guidelines label as high‑reactogenicity and requiring secondary clinician review.
- The patient is 58 years old, which falls in the 12‑to‑64 year adult dosing band where standard adult dosing applies.
- The patient has two pre‑existing conditions; while this does not meet the three‑or‑more condition trigger, it is below the two‑or‑more condition trigger that applies only to age ≥65.
- The biomarker level of 6.2 is described as meaningfully above the normal reference range, prompting dosing deferment or lowest tier dosing per guidelines.

## Retrieved Evidence Citations
- "Doses above 100 micrograms are considered high-reactogenicity doses and require secondary clinician review before administration."
- "patients in this age band with two or more relevant pre-existing conditions should be flagged for secondary clinician review regardless of dose, due"
- "Candidate dose exceeding 100 micrograms combined with an elevated biomarker level."
- "Three or more relevant pre-existing conditions at time of screening."
- "Patients presenting with an inflammatory biomarker level meaningfully above the normal reference range at the time of screening should have dosing deferred until the biomarker returns to a normal range, or should receive the lowest clinically appropriate dose tier with enhanced post-administration monitoring, at the administering clinician's discretion."
- "Ages 12 to 64 years: standard adult dosing range as listed in Section 2.1."

## Unknown or Unsupported Information
- Guidelines do not provide a numeric cutoff value for the biomarker level.
- Guidelines do not specify a recommended dose for a 120 µg administration in adults.
- No information on weight‑based dosing adjustments is provided.

## Evidence-Based Summary
- Synthetic ML model classifies risk as High with probability 0.8646.
- Guideline review notes that the 120 µg dose exceeds the >100 µg high‑reactogenicity threshold requiring secondary clinician review; the patient’s age places them in the standard adult dosing band; two pre‑existing conditions do not trigger the ≥3 condition rule; the elevated biomarker level suggests dosing deferment or lowest tier dosing.
- Guidelines lack a specific numeric biomarker cutoff and do not state an exact dosing recommendation for 120 µg in this age group.
