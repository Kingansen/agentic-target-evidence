# SPDX-FileCopyrightText: 2026 Patryk Orzechowski <patryk.orzechowski@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Propose a direction, modality and hypothesis type for a human to confirm.

A run that never says which way the target should be changed cannot use its
direction-of-effect gate: ``unspecified`` has no effect, so the gate used to
return ``unknown`` and the suitability cap never fired. The pipeline therefore
proposes a hypothesis from the evidence it already has and shows that proposal
at the human-review pause. The proposal is a starting point the reviewer
confirms or replaces. It is never a silent ``unspecified``, and it is never an
empty form the reviewer must fill in with no suggestion.

Pure module: no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from services.evidence.evidence_role import _same_gene, named_drug_targets

DEFINED_DIRECTIONS = frozenset({"inhibit", "activate", "degrade", "modulate", "restore"})
HYPOTHESIS_TYPES = frozenset({"direct_target", "synthetic_lethal_partner", "predictive_biomarker"})
MODALITIES = frozenset(
    {
        "small_molecule",
        "antibody",
        "gene_therapy",
        "ASO_siRNA",
        "degrader",
        "cell_therapy",
        "other",
    }
)

_ONCOLOGY = re.compile(
    r"\b(?:cancer|carcinoma|tumou?r|leukemia|lymphoma|melanoma|sarcoma|myeloma)\b",
    re.IGNORECASE,
)
_LOF = re.compile(
    r"\b(?:loss[- ]of[- ]function|haploinsufficien\w*|tumou?r suppressor|truncating)\b",
    re.IGNORECASE,
)
_GOF = re.compile(r"\b(?:gain[- ]of[- ]function)\b", re.IGNORECASE)


def direction_is_specified(direction: str | None) -> bool:
    """A direction the direction-of-effect gate can score. ``unspecified`` is not one."""
    return str(direction or "").strip().lower() in DEFINED_DIRECTIONS


def propose_hypothesis(
    *,
    gene: str = "",
    disease: str = "",
    direction: str | None = None,
    modality: str | None = None,
    hypothesis_type: str | None = None,
    context_gene: str | None = None,
    context_state: str | None = None,
    texts: list[str] | tuple[str, ...] = (),
    known_drug_effects: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """A filled-in hypothesis. Every field the reviewer must confirm is already set.

    A direction, modality or hypothesis type the caller already chose is kept.
    Only the fields they left blank are proposed, and the rationale says which
    is which so a confirmation is not a second guess.
    """
    blob = "\n".join(t for t in texts if t)
    disease_blob = f"{disease}\n{blob}"
    oncology = bool(_ONCOLOGY.search(disease_blob))
    lof = bool(_LOF.search(blob))
    gof = bool(_GOF.search(blob))
    partners: list[str] = []
    for name in named_drug_targets(blob):
        if (
            gene
            and name.upper() not in {p.upper() for p in partners}
            and not _same_gene(name, gene)
        ):
            partners.append(name)

    effects = {str(e).lower() for e in known_drug_effects if e}
    reasons: list[str] = []

    requested = str(direction or "").strip().lower()
    if direction_is_specified(requested):
        proposed_direction = requested
        reasons.append(f"Direction {proposed_direction} was set on the run request.")
    elif effects == {"decrease"}:
        proposed_direction = "inhibit"
        reasons.append(
            "Known drugs acting on this gene decrease its activity, so the proposal is inhibit."
        )
    elif effects == {"increase"}:
        proposed_direction = "activate"
        reasons.append(
            "Known drugs acting on this gene increase its activity, so the proposal is activate."
        )
    elif lof and oncology and not effects:
        # Inhibiting a tumour suppressor repeats the lesion. Restoring it is the
        # direction the genetics support; a partner drug (PARP inhibitors in a
        # BRCA-mutant cancer) is a different hypothesis and is named, not assumed.
        proposed_direction = "restore"
        reasons.append(
            f"{gene or 'The gene'} reads as a loss-of-function causal gene in "
            f"{disease or 'this cancer'}. Inhibiting it would repeat the lesion, so the "
            "proposal is restore, for confirmation — not a silent inhibit."
        )
    elif lof and not oncology:
        proposed_direction = "restore"
        reasons.append(
            "Loss-of-function language and a non-cancer disease: the proposal is to restore "
            "the gene's activity."
        )
    elif gof:
        proposed_direction = "inhibit"
        reasons.append("Gain-of-function language: the proposal is to inhibit the gene.")
    else:
        proposed_direction = "inhibit"
        reasons.append(
            "No directional evidence was available to read. The proposal is inhibit, "
            "marked for confirmation; it is not a silent default and it is not 'unspecified'."
        )

    requested_type = str(hypothesis_type or "").strip().lower()
    if requested_type in HYPOTHESIS_TYPES:
        proposed_type = requested_type
        reasons.append(f"Hypothesis type {proposed_type} was set on the run request.")
    elif context_gene or (partners and lof and oncology and proposed_direction == "inhibit"):
        proposed_type = "synthetic_lethal_partner"
    elif lof and oncology and not effects and proposed_direction == "restore":
        # The gene explains who gets the disease. That is a biomarker hypothesis
        # until someone names the protein the drug actually binds.
        proposed_type = "predictive_biomarker"
        reasons.append(
            "The causal gene is proposed as a predictive biomarker (patient selection), "
            "not as the drugged target."
        )
    else:
        proposed_type = "direct_target"

    if partners and proposed_type != "direct_target":
        shown = ", ".join(partners[:4])
        reasons.append(
            f"The evidence names inhibitor(s) of {shown}, which "
            f"{'is not' if len(partners) == 1 else 'are not'} {gene or 'the query gene'}. "
            "To score that drug target, re-run with it as the gene and "
            f"{gene or 'this gene'} as context_gene (synthetic lethality) if that is the hypothesis."
        )

    requested_modality = str(modality or "").strip()
    if requested_modality in MODALITIES:
        proposed_modality = requested_modality
    elif proposed_direction == "restore":
        proposed_modality = "gene_therapy"
    elif proposed_direction == "degrade":
        proposed_modality = "degrader"
    else:
        proposed_modality = "small_molecule"

    proposed_context = str(context_gene or "").strip()
    proposed_state = str(context_state or "").strip()
    if proposed_type == "synthetic_lethal_partner" and not proposed_state:
        proposed_state = "loss_of_function"

    return {
        "direction": proposed_direction,
        "modality": proposed_modality,
        "hypothesis_type": proposed_type,
        "context_gene": proposed_context,
        "context_state": proposed_state,
        "rationale": " ".join(reasons),
        "partners_named": partners,
        # The reviewer is confirming a suggestion, not typing into a blank form.
        "needs_confirmation": True,
    }


def resolve_hypothesis(
    requested_direction: str | None,
    proposal: dict[str, Any],
    confirmation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The hypothesis the run proceeds with after the human-review pause.

    A direction the run already carried is kept. An unspecified or missing
    direction adopts the proposal. Keys on ``confirmation`` (the reviewer's
    answer) override either. The result is never ``unspecified``.
    """
    confirmation = {k: v for k, v in (confirmation or {}).items() if v not in (None, "")}

    def pick(field: str, allowed: frozenset[str] | None, fallback: str) -> str:
        raw = confirmation.get(field)
        if raw is None and field == "direction" and direction_is_specified(requested_direction):
            raw = requested_direction
        if raw is None:
            raw = proposal.get(field) or fallback
        text = str(raw).strip()
        if allowed is not None and text.lower() not in allowed and text not in allowed:
            text = str(proposal.get(field) or fallback)
        return text

    direction = pick("direction", DEFINED_DIRECTIONS, str(proposal.get("direction") or "inhibit"))
    return {
        "direction": direction.lower() if direction.lower() in DEFINED_DIRECTIONS else "inhibit",
        "modality": pick("modality", MODALITIES, str(proposal.get("modality") or "small_molecule")),
        "hypothesis_type": pick(
            "hypothesis_type",
            HYPOTHESIS_TYPES,
            str(proposal.get("hypothesis_type") or "direct_target"),
        ).lower(),
        "context_gene": str(
            confirmation.get("context_gene")
            if confirmation.get("context_gene") not in (None, "")
            else proposal.get("context_gene") or ""
        ),
        "context_state": str(
            confirmation.get("context_state")
            if confirmation.get("context_state") not in (None, "")
            else proposal.get("context_state") or ""
        ),
        "proposal": proposal,
    }


def texts_from_state(state: Mapping[str, Any]) -> list[str]:
    """Free text already on the run, for the proposal at the review pause."""
    texts: list[str] = []
    buckets = (
        "literature_evidence",
        "patent_evidence",
        "trial_evidence",
        "genetics_evidence",
        "openfda_evidence",
        "druggability_evidence",
        "extracted_claims",
    )
    for bucket in buckets:
        for item in state.get(bucket) or []:
            if isinstance(item, dict):
                claim = str(item.get("claim_text") or "")
                extra = item.get("extra") or {}
            else:
                claim = str(getattr(item, "claim_text", "") or "")
                extra = getattr(item, "extra", None) or {}
            if claim:
                texts.append(claim)
            if isinstance(extra, dict):
                for key in (
                    "title",
                    "abstract",
                    "brief_summary",
                    "mechanism_of_action",
                    "indications_and_usage",
                    "summary",
                ):
                    value = extra.get(key)
                    if isinstance(value, str) and value:
                        texts.append(value)
    return texts
