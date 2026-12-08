# SPDX-FileCopyrightText: 2026 Patryk Orzechowski <patryk.orzechowski@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Target-suitability score — deterministic, config-driven (config/scoring.yaml).

Computed from the lens verdicts, the candidate on-target liabilities and, only when
the direction-of-effect reading supports the hypothesis, a small Mendelian bonus.
The experiment agent's LLM only explains it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from services.evidence.liabilities import DIRECTION_HARM_SYSTEM

_DEFAULT_MENDELIAN_BONUS = 5
_DEFAULT_CONFIG_PATH = Path("config/scoring.yaml")


# ---------------------------------------------------------------------------
# Deterministic suitability score
# ---------------------------------------------------------------------------
#
# The score was a number the experiment LLM chose, which drifted between runs with the
# same lens verdicts and ignored liabilities the report had flagged. It is now computed
# from the lens verdicts, the candidate liabilities and (when direction agrees) a
# Mendelian bonus, with every weight in config/scoring.yaml; the LLM only writes the
# rationale around it.

_DEFAULT_LENS_WEIGHTS: dict[str, float] = {
    "genetics": 0.25,
    "clinical": 0.20,
    "safety": 0.20,
    "biology": 0.15,
    "regulatory": 0.10,
    "commercial": 0.10,
}
_DEFAULT_LIABILITY_POINTS: dict[str, float] = {"high": 4.0, "medium": 1.5, "low": 0.0}
_DEFAULT_LIABILITY_CAP = 15.0
_DEFAULT_HUMAN_EXPOSURE_FACTOR = 0.5
_DEFAULT_BANDS: list[tuple[int, str]] = [
    (75, "PROCEED"),
    (60, "PROCEED WITH CAUTION"),
    (45, "INVESTIGATE FURTHER"),
    (0, "DEPRIORITISE"),
]
_SIGN = {"support": 1.0, "oppose": -1.0}
_DEFAULT_DIRECTION_GATE: dict[str, float] = {"max": 30, "min_against": 0.5}


class ScoringConfig(BaseModel):
    lens_weights: dict[str, float] = dict(_DEFAULT_LENS_WEIGHTS)
    liability_points: dict[str, float] = dict(_DEFAULT_LIABILITY_POINTS)
    liability_penalty_cap: float = _DEFAULT_LIABILITY_CAP
    human_exposure_factor: float = _DEFAULT_HUMAN_EXPOSURE_FACTOR
    mendelian_direction_bonus: int = _DEFAULT_MENDELIAN_BONUS
    bands: list[tuple[int, str]] = list(_DEFAULT_BANDS)
    direction_gate: dict[str, float] = dict(_DEFAULT_DIRECTION_GATE)


def load_scoring_config(path: Path | None = None) -> ScoringConfig:
    path = path or _DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if path.exists():
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    cfg = ScoringConfig()
    return cfg.model_copy(
        update={
            "lens_weights": {**cfg.lens_weights, **(data.get("lens_weights") or {})},
            "liability_points": {**cfg.liability_points, **(data.get("liability_points") or {})},
            "liability_penalty_cap": float(
                data.get("liability_penalty_cap", cfg.liability_penalty_cap)
            ),
            "human_exposure_factor": float(
                data.get("human_exposure_factor", cfg.human_exposure_factor)
            ),
            # The old ``mendelian_causality_score_floor`` key is ignored on purpose:
            # a leftover 70 in a local yaml must not put the floor back.
            "mendelian_direction_bonus": int(
                data.get("mendelian_direction_bonus", cfg.mendelian_direction_bonus)
            ),
            "bands": sorted(((int(b["min"]), str(b["label"])) for b in data["bands"]), reverse=True)
            if data.get("bands")
            else cfg.bands,
            "direction_gate": {
                **cfg.direction_gate,
                **{str(k): float(v) for k, v in (data.get("direction_gate") or {}).items()},
            },
        }
    )


class LensContribution(BaseModel):
    lens: str
    verdict: str
    confidence: float
    weight: float
    points: float  # signed contribution to the 0–100 score, before liabilities


class SuitabilityScore(BaseModel):
    score: int
    band: str
    evidence_score: float  # 0–100 from the lens verdicts alone
    liability_penalty: float
    # True when the conditional Mendelian bonus was added. The key keeps its old
    # name so a score breakdown written before the floor was removed still loads;
    # it no longer means "the score was lifted to 70".
    mendelian_floor_applied: bool
    direction_gate: str = ""  # "cap 30" when the direction-of-effect gate applied
    lenses_with_verdict: int
    contributions: list[LensContribution]
    notes: list[str]


# Safety-lens liability statuses that leave a liability open for the score.
_OPEN_STATUSES = frozenset({"unresolved", "confirmed_in_humans"})


def _counted_liabilities(
    liabilities: list[dict[str, Any]], statuses: list[str] | None, requested_drug_approved: bool
) -> tuple[list[dict[str, Any]], str]:
    """The liabilities the score subtracts, and why the others are not counted."""
    if statuses is None or len(statuses) != len(liabilities):
        return list(liabilities), ""
    if requested_drug_approved:
        return (
            [],
            "a same-direction drug is approved in the indication; its label is the accepted risk",
        )
    counted = [li for li, st in zip(liabilities, statuses, strict=True) if st in _OPEN_STATUSES]
    return counted, "the others were settled by human data in the safety lens"


def compute_suitability(
    lens_verdicts: list[dict[str, Any]],
    *,
    liabilities: list[dict[str, Any]] | None = None,
    liability_statuses: list[str] | None = None,
    human_exposure: bool = False,
    requested_drug_approved: bool = False,
    mendelian_grade: bool = False,
    direction_verdict: str = "",
    direction_against: float = 0.0,
    no_target_precedent: bool = False,
    config: ScoringConfig | None = None,
) -> SuitabilityScore:
    """Score = 50 + 50 × (weighted mean of signed lens confidences) − liability penalty.

    A lens that is missing or ``insufficient_evidence`` keeps its weight with a zero
    signal, so missing evidence pulls the score toward 50 (uncertain) instead of being
    ignored. Liabilities subtract points by severity, halved (``human_exposure_factor``)
    when on-target drugs have human clinical exposure, which supersedes animal data. The
    safety lens has already weighed them, so when it reports a status per liability
    (``liability_statuses``, aligned with ``liabilities``) only those it left
    ``unresolved`` or ``confirmed_in_humans`` count, and none when a same-direction drug is
    approved in the indication (``requested_drug_approved``: its label is the
    accepted risk). Without statuses (a verdict cached before the lens recorded them) every liability counts.
    The disease-worsening liability never counts: the direction of effect enters the score
    through the genetics and clinical lenses and the direction gate only. Open
    liabilities count both here and through the safety verdict: one weighs each
    liability by severity, the other whether the target is safe overall.
    A Mendelian-grade gene earns a small bonus only when the direction-of-effect
    reading supports the hypothesis (``direction_verdict == "supports"``) and safety
    does not oppose and no counted high-severity liability is open. Causality alone
    does not lift the score: a tumour suppressor can be causal in the direction that
    should not be drugged. ``no_target_precedent`` records that drug records were
    retrieved but none of them act on this gene. Last, the direction-of-effect gate
    caps the score when the evidence on which way of changing the target helps
    (``direction_verdict`` / ``direction_against``,
    services/evidence/direction_of_effect.py) contradicts the requested direction.
    An unspecified request whose evidence determines a direction is that case: the
    reading's verdict is ``contradicts`` and this cap fires.
    """
    cfg = config or load_scoring_config()
    by_lens = {str(v.get("lens")): v for v in lens_verdicts if v.get("lens")}
    total_w = sum(cfg.lens_weights.values()) or 1.0
    contributions: list[LensContribution] = []
    signal = 0.0
    with_verdict = 0
    for lens, w in cfg.lens_weights.items():
        v = by_lens.get(lens) or {}
        verdict = str(v.get("overall_verdict") or "missing")
        conf = float(v.get("confidence") or 0.0)
        s = _SIGN.get(verdict, 0.0) * max(0.0, min(1.0, conf))
        if verdict in ("support", "oppose", "neutral"):
            with_verdict += 1
        signal += w * s
        contributions.append(
            LensContribution(
                lens=lens,
                verdict=verdict,
                confidence=round(conf, 3),
                weight=round(w / total_w, 3),
                points=round(50.0 * w * s / total_w, 1),
            )
        )
    evidence_score = 50.0 + 50.0 * signal / total_w

    # "The requested change worsens the disease" is efficacy evidence (a label warning,
    # the disease's own mechanism) that the genetics and clinical lenses and the
    # direction gate already count: the direction of effect enters the score once,
    # through them, never as a liability.
    keep = [li.get("system") != DIRECTION_HARM_SYSTEM for li in liabilities or []]
    candidates = [li for li, k in zip(liabilities or [], keep, strict=True) if k]
    statuses = liability_statuses
    if statuses is not None and len(statuses) == len(keep):
        statuses = [st for st, k in zip(statuses, keep, strict=True) if k]
    items, why_not = _counted_liabilities(candidates, statuses, requested_drug_approved)
    raw_penalty = sum(cfg.liability_points.get(str(li.get("severity")), 0.0) for li in items)
    factor = cfg.human_exposure_factor if human_exposure else 1.0
    penalty = min(cfg.liability_penalty_cap, raw_penalty * factor)
    notes: list[str] = []
    if candidates:
        counted = (
            f"{len(candidates)} candidate liabilit{'y' if len(candidates) == 1 else 'ies'}"
            if len(items) == len(candidates)
            else f"{len(items)} of {len(candidates)} candidate liabilities counted ({why_not})"
        )
        notes.append(
            f"{counted} (−{penalty:.1f})"
            + (
                "; halved for human clinical exposure to on-target drugs"
                if human_exposure and items
                else ""
            )
        )

    score = evidence_score - penalty
    floor_applied = False
    safety = str((by_lens.get("safety") or {}).get("overall_verdict") or "")
    high_open = any(li.get("severity") == "high" for li in items) and not human_exposure
    # Bonus, not a floor. It applies only when the direction evidence supports the
    # hypothesis under test. An unknown or contradicted direction gets nothing,
    # however strong the Mendelian causality is.
    if mendelian_grade and direction_verdict == "supports" and cfg.mendelian_direction_bonus:
        if safety == "oppose" or high_open:
            notes.append(
                "Mendelian direction bonus not applied: safety opposes or a "
                "high-severity liability is open"
            )
        else:
            score += float(cfg.mendelian_direction_bonus)
            floor_applied = True
            notes.append(
                "Mendelian direction bonus applied "
                f"(+{cfg.mendelian_direction_bonus}): human genetics and the "
                "direction-of-effect reading support the hypothesis"
            )
    elif mendelian_grade:
        notes.append(
            "Mendelian causality noted, no score bonus: the direction-of-effect "
            "reading does not support the hypothesis"
        )
    if no_target_precedent:
        notes.append(
            "No drugged-target regulatory or clinical precedent "
            "(drug records in this run do not act on the query gene)"
        )
    dgate = cfg.direction_gate
    direction_applied = ""
    if (
        direction_verdict == "contradicts"
        and direction_against >= dgate.get("min_against", 0.5)
        and "max" in dgate
        and score > dgate["max"]
    ):
        score, direction_applied = float(dgate["max"]), f"cap {dgate['max']:g}"
        notes.append(
            f"Direction-of-effect {direction_applied} applied: the evidence on which way of "
            f"changing the target helps contradicts the requested direction "
            f"(strength {direction_against:.2f})"
        )
    if with_verdict < len(cfg.lens_weights):
        notes.append(
            f"{with_verdict}/{len(cfg.lens_weights)} lenses reached a verdict; "
            "missing lenses count as uncertain (50)"
        )

    final = int(round(max(0.0, min(100.0, score))))
    band = next((label for lo, label in cfg.bands if final >= lo), cfg.bands[-1][1])
    return SuitabilityScore(
        score=final,
        band=band,
        evidence_score=round(evidence_score, 1),
        liability_penalty=round(penalty, 1),
        mendelian_floor_applied=floor_applied,
        direction_gate=direction_applied,
        lenses_with_verdict=with_verdict,
        contributions=contributions,
        notes=notes,
    )
