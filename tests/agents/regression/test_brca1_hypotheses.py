# SPDX-FileCopyrightText: 2026 Patryk Orzechowski <patryk.orzechowski@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""BRCA1 is a causal gene. PARP is the drug target. Four hypotheses, four verdicts.

No network and no model call that leaves the process: lens replies are
CompletionResult objects on an AsyncMock, the same pattern as the other agent
tests. The direction reading, the evidence-role filter and the suitability
score are the real deterministic code.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from agents.interpretation._lens_base import claim_matches_lens
from agents.synthesis.experiment.agent import ExperimentAgent
from core.routing.providers.base import CompletionResult
from schemas.evidence import CoreClaim, DataClass, EvidenceType, Provenance
from services.decision.suitability import compute_suitability
from services.evidence.direction_of_effect import DirectionObservation, assess_direction
from services.evidence.evidence_role import classify_evidence_role
from services.evidence.hypothesis import propose_hypothesis, resolve_hypothesis
from tests.agents.conftest import make_task_msg

_PROV = Provenance(agent_name="t", timestamp=datetime(2026, 1, 1, tzinfo=UTC), trace_id="t")

_OLAPARIB = (
    "Olaparib, a PARP inhibitor, is approved for germline BRCA-mutated HER2-negative "
    "breast cancer. Talazoparib, a PARP inhibitor, is approved in the same population."
)
_TRIAL = (
    "NCT12345678: olaparib, a PARP inhibitor, in patients with gBRCAm HER2-negative "
    "breast cancer. Eligibility requires a BRCA1 mutation."
)
_PATENT = "Patent on PARP inhibitors for the treatment of BRCA-deficient breast cancer."
_CAUSAL = "Germline pathogenic variants in BRCA1, a tumour suppressor, predispose to breast cancer."


def _claim(gene: str, text: str, evidence_type: EvidenceType, **extra) -> CoreClaim:
    role = extra.pop("evidence_role", None)
    if role is None:
        role = classify_evidence_role(
            gene=gene, text=text, target_relation=extra.get("target_relation")
        )
    return CoreClaim(
        evidence_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        gene=gene,
        disease="breast cancer",
        evidence_type=evidence_type,
        claim_text=text,
        evidence_role=role,
        provenance=_PROV,
        classification=DataClass.NON_SENSITIVE,
        **extra,
    )


def _brca_records() -> list[CoreClaim]:
    return [
        _claim("BRCA1", _CAUSAL, EvidenceType.GENETICS),
        _claim("BRCA1", _OLAPARIB, EvidenceType.REGULATORY, target_relation="indication"),
        _claim("BRCA1", _TRIAL, EvidenceType.CLINICAL_TRIAL),
        _claim("BRCA1", _PATENT, EvidenceType.PATENT),
    ]


def _parp_records() -> list[CoreClaim]:
    return [
        _claim("PARP1", _OLAPARIB, EvidenceType.REGULATORY),
        _claim("PARP1", _TRIAL, EvidenceType.CLINICAL_TRIAL),
        _claim("PARP1", _PATENT, EvidenceType.PATENT),
    ]


def _lof_harms() -> DirectionObservation:
    """Losing BRCA1 causes breast cancer, so the evidence favours restoring it."""
    return DirectionObservation(
        perturbation="decrease",
        outcome="harm",
        evidence="mendelian",
        weight=0.8,
        source="ClinGen",
        detail="germline loss of BRCA1 causes breast cancer",
    )


def _parp_drug_helps() -> DirectionObservation:
    return DirectionObservation(
        perturbation="decrease",
        outcome="benefit",
        evidence="approved_drug",
        weight=0.9,
        source="olaparib",
        detail="olaparib, a PARP inhibitor, is approved in BRCA-mutated breast cancer",
    )


def _completion(content: str) -> CompletionResult:
    return CompletionResult(
        content=content, model_used="mock-model", input_tokens=10, output_tokens=10, latency_ms=1
    )


def _lenses(**pairs: tuple[str, float]) -> list[dict]:
    return [
        {"lens": name, "overall_verdict": verdict, "confidence": conf}
        for name, (verdict, conf) in pairs.items()
    ]


_HIGH = _lenses(
    genetics=("support", 0.9),
    biology=("support", 0.8),
    clinical=("support", 0.9),
    safety=("support", 0.7),
    commercial=("support", 0.6),
    regulatory=("support", 0.9),
)


def test_parp_inhibitor_evidence_is_not_brca1_target_precedent():
    records = _brca_records()
    drugish = [c for c in records if c.evidence_type != EvidenceType.GENETICS]
    assert {c.evidence_role for c in drugish} <= {
        "predictive_biomarker",
        "synthetic_lethal_context",
        "indication_precedent",
    }
    for claim in drugish:
        for lens in ("clinical", "regulatory", "safety", "commercial"):
            assert claim_matches_lens(claim, lens) is False
    causal = next(c for c in records if c.evidence_type == EvidenceType.GENETICS)
    assert causal.evidence_role == "causal_gene"


def test_the_same_sentences_are_parp1_drug_precedent():
    label, trial, patent = _parp_records()
    assert label.evidence_role == trial.evidence_role == patent.evidence_role == "drugged_target"
    assert claim_matches_lens(label, "regulatory") is True
    assert claim_matches_lens(trial, "clinical") is True
    assert claim_matches_lens(patent, "commercial") is True


def test_h1_inhibiting_brca1_is_deprioritised():
    reading = assess_direction("decrease", [_lof_harms()])
    assert reading.verdict == "contradicts"
    score = compute_suitability(
        _HIGH,
        mendelian_grade=True,
        direction_verdict=reading.verdict,
        direction_against=reading.against,
        no_target_precedent=True,
    )
    assert score.band == "DEPRIORITISE"
    assert score.score <= 30
    assert score.direction_gate.startswith("cap")
    assert not score.mendelian_floor_applied
    assert any("No drugged-target" in n for n in score.notes)


def test_h2_restoring_brca1_is_at_most_caution_and_has_no_precedent():
    reading = assess_direction("increase", [_lof_harms()])
    assert reading.verdict == "supports"
    # Biology can support the mechanism while tractability stays modest, and
    # there is no drug that restores BRCA1, so clinical and regulatory are empty.
    cautious = _lenses(
        genetics=("support", 0.85),
        biology=("support", 0.45),
        clinical=("insufficient_evidence", 0.0),
        safety=("neutral", 0.4),
        commercial=("neutral", 0.4),
        regulatory=("insufficient_evidence", 0.0),
    )
    score = compute_suitability(
        cautious,
        mendelian_grade=True,
        direction_verdict=reading.verdict,
        direction_against=reading.against,
        no_target_precedent=True,
    )
    assert score.band != "PROCEED"
    assert score.score < 75
    assert score.mendelian_floor_applied
    assert any("No drugged-target" in n for n in score.notes)


def test_h3_parp1_in_brca1_deficient_context_can_proceed():
    reading = assess_direction("decrease", [_parp_drug_helps()])
    assert reading.verdict == "supports"
    score = compute_suitability(
        _HIGH,
        mendelian_grade=False,
        direction_verdict=reading.verdict,
        direction_against=reading.against,
    )
    assert score.band == "PROCEED"
    assert score.direction_gate == ""


def test_unspecified_direction_does_not_silence_the_gate():
    reading = assess_direction("unknown", [_lof_harms()])
    assert reading.verdict == "contradicts"
    assert reading.against >= 0.5
    capped = compute_suitability(
        _HIGH, direction_verdict=reading.verdict, direction_against=reading.against
    )
    assert capped.score <= 30 and capped.direction_gate.startswith("cap")
    # No evidence: still unknown, and the empty-request reading renders nothing.
    empty = assess_direction("unknown", [])
    assert empty.verdict == "unknown" and empty.render() == ""


def test_a_missing_direction_is_proposed_not_left_unspecified():
    proposal = propose_hypothesis(
        gene="BRCA1",
        disease="breast cancer",
        direction="unspecified",
        texts=[_CAUSAL, _OLAPARIB],
    )
    assert proposal["direction"] != "unspecified"
    assert proposal["direction"] == "restore"
    assert proposal["hypothesis_type"] == "predictive_biomarker"
    assert proposal["needs_confirmation"] is True
    assert "PARP" in proposal["rationale"]
    resolved = resolve_hypothesis("unspecified", proposal, None)
    assert resolved["direction"] == "restore"
    # A direction the caller already set is kept; the proposal does not overwrite it.
    kept = resolve_hypothesis("inhibit", proposal, None)
    assert kept["direction"] == "inhibit"
    # The reviewer can replace the proposal.
    confirmed = resolve_hypothesis(
        "",
        proposal,
        {
            "direction": "inhibit",
            "hypothesis_type": "synthetic_lethal_partner",
            "context_gene": "PARP1",
        },
    )
    assert confirmed["direction"] == "inhibit"
    assert confirmed["context_gene"] == "PARP1"


@pytest.mark.asyncio
async def test_h4_biomarker_hypothesis_is_not_scored(run_id, trace_id, mock_router):
    router, provider = mock_router
    provider.complete = AsyncMock(
        return_value=_completion('[{"rationale": "should not be asked"}]')
    )
    from harness.context import RunContext

    ctx = RunContext(run_id=run_id, trace_id=trace_id, router=router)
    msg = make_task_msg(
        "experiment",
        {
            "target_gene": "BRCA1",
            "disease": "breast cancer",
            "hypothesis_type": "predictive_biomarker",
            "lens_verdicts": _HIGH,
        },
        run_id,
        trace_id,
    )
    result = await ExperimentAgent().run(msg, ctx)
    first = result.payload["experiment_results"][0]
    assert first["band"] == "NOT_SCORED"
    assert first["score"] is None
    assert first["stub"] == "diagnostic_patient_selection"
    provider.complete.assert_not_called()


@pytest.mark.asyncio
async def test_h1_score_through_the_experiment_agent(run_id, trace_id, mock_router):
    """The agent path, with a mocked rationale, applies the direction cap."""
    router, provider = mock_router
    provider.complete = AsyncMock(
        return_value=_completion(
            '[{"rationale": "Inhibiting a tumour suppressor repeats the lesion."}]'
        )
    )
    from harness.context import RunContext

    ctx = RunContext(run_id=run_id, trace_id=trace_id, router=router)
    reading = assess_direction("decrease", [_lof_harms()])
    msg = make_task_msg(
        "experiment",
        {
            "target_gene": "BRCA1",
            "disease": "breast cancer",
            "hypothesis_type": "direct_target",
            "direction": "inhibit",
            "lens_verdicts": _HIGH,
            "genetics_floor_signals": {
                "high_star_plp": 2,
                "plp_count": 3,
                "clingen_classification": "Definitive",
            },
            "direction_reading": reading.model_dump(mode="json"),
            "no_target_precedent": True,
        },
        run_id,
        trace_id,
    )
    result = await ExperimentAgent().run(msg, ctx)
    first = result.payload["experiment_results"][0]
    assert first["band"] == "DEPRIORITISE"
    assert first["score"] <= 30
    assert first["score_breakdown"]["mendelian_floor_applied"] is False
    assert any("No drugged-target" in n for n in first["score_breakdown"]["notes"])
