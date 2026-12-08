# SPDX-FileCopyrightText: 2026 Patryk Orzechowski <patryk.orzechowski@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""What a record is evidence of: the gene's causality, a drug on that gene, a
biomarker, or the genetic context of a drug that acts on a different protein.

A PARP inhibitor approved in BRCA-mutant breast cancer is evidence that PARP is a
drug target and that a BRCA mutation selects the patients. It is not evidence that
BRCA1 itself has been drugged. Lenses that ask "has a drug acting on this target
reached the clinic / a label / a patent?" (clinical, regulatory, safety, commercial)
read only ``drugged_target``. The other roles stay available to genetics and biology.

Classification is deterministic. The model is not asked to decide it: a free-text
tag is how PARP-inhibitor sentences were filed under BRCA1.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from core.evidence_text import mentions_term

EvidenceRole = Literal[
    "causal_gene",
    "drugged_target",
    "predictive_biomarker",
    "synthetic_lethal_context",
    "indication_precedent",
    "unrelated",
]

# Lenses that treat a drug record as precedent for the target under test.
# ``indication_precedent`` (a drug approved in the disease by another mechanism)
# is not precedent for this target; the commercial lens still sees the separate
# disease-keyed competition aggregate.
PRECEDENT_LENSES = frozenset({"clinical", "regulatory", "safety", "commercial"})
PRECEDENT_ROLES = frozenset({"drugged_target"})

# "(PARP) inhibitor" is how labels write the target between the enzyme name and the class.
_INHIBITOR = re.compile(
    r"\b([A-Za-z][A-Za-z0-9]{1,14})\)?\s+inhibitors?\b",
    re.IGNORECASE,
)
_INHIBITOR_OF = re.compile(
    r"\binhibitors?\s+of\s+([A-Za-z][A-Za-z0-9]{1,14})\b",
    re.IGNORECASE,
)
_SYNTHETIC = re.compile(r"\bsynthetic(?:ally)?\s+lethal\b", re.IGNORECASE)
# Strong causal language. A bare "causes" matches outcome sentences ("the drug
# caused nausea") and would file them as the gene's causality.
_CAUSAL = re.compile(
    r"\b(?:germline|pathogenic variant|tumou?r suppressor|haploinsufficien\w+|"
    r"loss-of-function variants?|predispos(?:e|es|ing) to)\b",
    re.IGNORECASE,
)


def _same_gene(named: str, gene: str) -> bool:
    """``PARP`` and ``PARP1`` name one target; ``PCSK9`` does not name ``PCSK90``."""
    a, b = named.upper(), gene.upper()
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) >= 3 and len(b) >= 3:
        if b.startswith(a) and b[len(a) :].isdigit():
            return True
        if a.startswith(b) and a[len(b) :].isdigit():
            return True
    return False


def _gene_forms(gene: str) -> list[str]:
    """Symbol plus the stem papers use ("BRCA" for BRCA1, "PARP" for PARP1)."""
    forms = [gene]
    stem = re.sub(r"\d+$", "", gene)
    if len(stem) >= 3 and stem.upper() != gene.upper():
        forms.append(stem)
    return forms


def named_drug_targets(text: str) -> list[str]:
    """Gene symbols a sentence names as the thing an inhibitor acts on."""
    found: list[str] = []
    for rx in (_INHIBITOR, _INHIBITOR_OF):
        found.extend(m.group(1) for m in rx.finditer(text or ""))
    return found


def _biomarker(gene: str, text: str) -> bool:
    """The text uses ``gene`` as a mutation or deficiency that selects patients."""
    for form in _gene_forms(gene):
        escaped = re.escape(form)
        rx = re.compile(
            rf"\b(?:g{escaped}m|{escaped}[- ]mutat\w*|{escaped}[- ]deficien\w*|"
            rf"{escaped}\s+loss(?:\s+of\s+function)?|"
            rf"loss[- ]of[- ]function\s+{escaped}|{escaped}[- ]mutant)\b",
            re.IGNORECASE,
        )
        if rx.search(text):
            return True
    return False


def _deficient(gene: str, text: str) -> bool:
    for form in _gene_forms(gene):
        escaped = re.escape(form)
        if re.search(
            rf"\b(?:{escaped}[- ]deficien\w*|{escaped}\s+loss(?:\s+of\s+function)?|"
            rf"loss[- ]of[- ]function\s+(?:in\s+)?{escaped})\b",
            text,
            re.IGNORECASE,
        ):
            return True
    return False


def classify_evidence_role(
    *,
    gene: str,
    text: str = "",
    target_relation: str | None = None,
    mechanism_text: str = "",
) -> EvidenceRole | None:
    """The record's role for ``gene``, or None when the text does not say.

    None leaves the existing type/topic routing alone. A positive role is what
    stops a PARP-inhibitor label from being read as BRCA1 target precedent.
    """
    blob = " ".join(part for part in (text, mechanism_text) if part).strip()
    # A retrieval stamp that the drug's mechanism target is this gene wins.
    # "acts_on_target" is that stamp. It is not inferred from the disease name.
    if target_relation == "acts_on_target":
        return "drugged_target"
    if mechanism_text and gene and mentions_term(mechanism_text, gene):
        return "drugged_target"

    named = named_drug_targets(blob)
    acts_on_query = any(_same_gene(n, gene) for n in named) if gene else False
    acts_on_other = [n for n in named if gene and not _same_gene(n, gene)]
    biomarker = bool(gene) and _biomarker(gene, blob)
    synthetic = bool(_SYNTHETIC.search(blob))
    deficient = bool(gene) and _deficient(gene, blob)

    if acts_on_query and not acts_on_other:
        return "drugged_target"
    if acts_on_other and (biomarker or synthetic or deficient):
        if synthetic or deficient:
            return "synthetic_lethal_context"
        return "predictive_biomarker"
    if acts_on_other and target_relation == "indication":
        return "indication_precedent"
    if target_relation == "indication":
        if biomarker or deficient:
            return (
                "synthetic_lethal_context" if (synthetic or deficient) else "predictive_biomarker"
            )
        return "indication_precedent"
    if target_relation == "other":
        return "unrelated"
    if biomarker or deficient:
        return "synthetic_lethal_context" if (synthetic or deficient) else "predictive_biomarker"
    if gene and _CAUSAL.search(blob) and mentions_term(blob, gene):
        return "causal_gene"
    return None


def no_drugged_target_precedent(claims: list[Any]) -> bool:
    """Drug-like claims were retrieved, and none of them is precedent for this gene.

    Clinical trials, labels and patents that name a different protein (a PARP
    inhibitor on a BRCA1 run) make this true. A run with no drug records at all
    does not: absence of trials is a coverage gap, not a mis-filed precedent.
    """
    drugish: list[Any] = []
    for claim in claims:
        et = getattr(claim, "evidence_type", None)
        et_val = str(getattr(et, "value", et) or "")
        if (
            et_val in {"regulatory", "clinical_trial", "patent"}
            or getattr(claim, "target_relation", None)
            or getattr(claim, "evidence_role", None)
        ):
            drugish.append(claim)
    if not drugish:
        return False
    # Local import: _lens_base imports this module.
    from agents.interpretation._lens_base import claim_matches_lens

    return not any(
        claim_matches_lens(claim, "clinical") or claim_matches_lens(claim, "regulatory")
        for claim in drugish
    )


def role_blocks_precedent(role: str | None, lens: str) -> bool:
    """A clinical/regulatory/safety/commercial lens may not cite this role as the
    target's own drug precedent."""
    return bool(lens in PRECEDENT_LENSES and role is not None and role not in PRECEDENT_ROLES)


def text_from_extra(extra: dict[str, Any] | None, *parts: str) -> str:
    """Join a record's free-text fields into one string for classification."""
    extra = extra or {}
    chunks: list[str] = [p for p in parts if p]
    for key in (
        "title",
        "abstract",
        "brief_summary",
        "mechanism_of_action",
        "indications_and_usage",
        "claim_text",
    ):
        value = extra.get(key)
        if isinstance(value, str) and value:
            chunks.append(value)
    interventions = extra.get("interventions")
    if isinstance(interventions, list):
        chunks.extend(str(item) for item in interventions if item)
    criteria = extra.get("participation_criteria")
    if isinstance(criteria, dict):
        chunks.extend(str(v) for v in criteria.values() if isinstance(v, str))
    elif isinstance(criteria, str):
        chunks.append(criteria)
    return "\n".join(chunks)
