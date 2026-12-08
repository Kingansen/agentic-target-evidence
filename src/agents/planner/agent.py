# SPDX-FileCopyrightText: 2026 Patryk Orzechowski <patryk.orzechowski@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""PlannerAgent request models and state helpers.

Shared building blocks for the gene-target validation pipeline: the user-facing
request models and the helpers that seed PipelineState. The live FastAPI app and
its background-task drivers are defined in ``agents/planner/main.py``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, cast
from uuid import UUID

from pydantic import BaseModel

from mcp_servers.ontology.tools import (
    HGNCResult,
    MondoResult,
    resolve_hgnc_symbol,
    resolve_mondo_term,
)
from schemas.state import PipelineState

DEFAULT_STEP_BUDGET = 200


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class RunRequest(BaseModel):
    target_gene: str
    disease: str
    # Empty means "propose a direction at the review pause". ``unspecified`` is
    # still accepted from older clients and is treated the same way.
    direction: str = ""
    modality: str = ""
    hypothesis_type: str = ""
    context_gene: str = ""
    context_state: str = ""
    population: str | None = None
    tissue: str | None = None
    step_budget: int = DEFAULT_STEP_BUDGET
    force_refresh: bool = False
    # Optional caller-supplied IDs bypass automatic resolution via Open Targets search.
    # Use these when you know the correct EFO/MONDO/Ensembl ID and want a deterministic run.
    gene_id: str | None = None
    disease_id: str | None = None


class HitlApproveRequest(BaseModel):
    overrides: dict[str, bool] = {}
    # Optional confirmation of the proposal shown at the review pause. Omitted
    # fields keep the proposal (or a direction the run already carried).
    direction: str | None = None
    modality: str | None = None
    hypothesis_type: str | None = None
    context_gene: str | None = None
    context_state: str | None = None

    def confirmation(self) -> dict[str, str]:
        raw = {
            "direction": self.direction,
            "modality": self.modality,
            "hypothesis_type": self.hypothesis_type,
            "context_gene": self.context_gene,
            "context_state": self.context_state,
        }
        return {k: v for k, v in raw.items() if v}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _resolve_ontology_context(
    target_gene: str, disease: str, gene_id: str, disease_id: str
) -> dict[str, Any]:
    """Best-effort HGNC/MONDO enrichment alongside the existing Open Targets
    gene_id/disease_id resolution.

    HGNC is always asked: its approved symbol, name, aliases, previous symbols and NCBI
    Gene id are how literature mentions are grounded to the target
    (services/evidence/grounding.py), whether or not the Ensembl id was supplied. MONDO
    adds disease cross-references (OMIM/DOID/EFO) for later crosswalking, and is only
    queried when the disease id is missing. A lookup failure never blocks the
    pipeline — it just leaves resolved_context sparse.
    """
    resolved_context: dict[str, Any] = {}
    lookups: list[Coroutine[Any, Any, HGNCResult | MondoResult]] = [
        resolve_hgnc_symbol(target_gene)
    ]
    if not disease_id:
        lookups.append(resolve_mondo_term(disease))

    results = await asyncio.gather(*lookups, return_exceptions=True)
    for result in results:
        if isinstance(result, HGNCResult):
            resolved_context.update(hgnc_context(result))
        elif isinstance(result, MondoResult):
            resolved_context["mondo_id"] = result.mondo_id
            resolved_context["mondo_label"] = result.label
            for xref_key, ctx_key in (
                ("efo", "efo_id"),
                ("omim", "omim_xref"),
                ("doid", "doid_xref"),
            ):
                if result.xrefs.get(xref_key):
                    resolved_context[ctx_key] = result.xrefs[xref_key][0]
    return resolved_context


def hgnc_context(result: HGNCResult) -> dict[str, Any]:
    """The target's HGNC record as ``resolved_context`` fields."""
    return {
        "hgnc_symbol": result.symbol,
        "hgnc_id": result.hgnc_id,
        "gene_name": result.name,
        "gene_aliases": list(result.aliases),
        "previous_symbols": list(result.previous_symbols),
        "ncbi_gene_id": result.entrez_id,
    }


def _make_initial_state(
    run_id: UUID,
    req: RunRequest,
    gene_id: str = "",
    disease_id: str = "",
    model_fingerprint: str = "",
    resolved_context: dict[str, Any] | None = None,
) -> PipelineState:
    return cast(
        "PipelineState",
        {
            "run_id": run_id,
            "target_gene": req.target_gene,
            "disease": req.disease,
            "direction": req.direction,
            "modality": req.modality,
            "hypothesis_type": req.hypothesis_type,
            "context_gene": req.context_gene,
            "context_state": req.context_state,
            "population": req.population,
            "tissue": req.tissue,
            "gene_id": gene_id,
            "disease_id": disease_id,
            "resolved_context": resolved_context or {},
            "model_fingerprint": model_fingerprint,
            "force_refresh": req.force_refresh,
            "literature_evidence": [],
            "patent_evidence": [],
            "trial_evidence": [],
            "opentargets_evidence": [],
            "genetics_evidence": [],
            "omics_evidence": [],
            "functional_evidence": [],
            "screened_evidence": [],
            "extracted_claims": [],
            "lens_verdicts": [],
            "agreement_map": None,
            "experiment_results": [],
            "critiques": [],
            "review_gaps": [],
            "report_uri": None,
            "investigation_summary": "",
            "investigation_tools_used": [],
            "investigation_error": "",
            "step_budget_remaining": req.step_budget,
            "loop_counters": {},
            "hitl_approved": False,
            "hitl_overrides": {},
            "failed_lenses": [],
            "failed_sources": [],
            "degradations": [],  # the run's ledger starts empty, so "none" is recorded
            "rerun_count": 0,
            "messages": [],
        },
    )
