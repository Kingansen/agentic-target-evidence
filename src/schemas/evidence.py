# SPDX-FileCopyrightText: 2026 Patryk Orzechowski <patryk.orzechowski@gmail.com>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, HttpUrl


class DataClass(StrEnum):
    SENSITIVE = "SENSITIVE"
    NON_SENSITIVE = "NON_SENSITIVE"


ClaimPerturbation = Literal["decrease", "increase", "none"]
ClaimOutcome = Literal["benefit", "harm", "adverse", "none"]
# How a drug record relates to the target: the drug acts on it, it is approved in the
# indication by another mechanism, or neither (found by text search only). Set at
# retrieval (core.evidence_text.target_relation); lenses accept only the relations their
# question is about (agents/interpretation/_lens_base.LENS_TARGET_RELATIONS).
TargetRelation = Literal["acts_on_target", "indication", "other"]
# What the record is evidence of for the run gene. A PARP inhibitor in a BRCA-mutant
# cancer is ``drugged_target`` for PARP1 and ``predictive_biomarker`` /
# ``synthetic_lethal_context`` for BRCA1 — not BRCA1 target precedent.
# ``indication_precedent`` is a drug approved in the disease by another mechanism.
# Stamped deterministically (services/evidence/evidence_role.py). None leaves the
# historical type/topic routing unchanged.
EvidenceRole = Literal[
    "causal_gene",
    "drugged_target",
    "predictive_biomarker",
    "synthetic_lethal_context",
    "indication_precedent",
    "unrelated",
]


class Direction(StrEnum):
    """Therapeutic hypothesis direction — part of the run entity
    ``(gene, disease, direction)`` and stamped on every claim.

    ``restore`` is the direction a loss-of-function causal gene needs (put the
    activity back). ``drug_precedent.requested_effect`` already mapped it to
    ``increase``; the enum did not, so a restore hypothesis could not be stored.
    ``unspecified`` remains so rows that predate direction still load. A new run
    does not silently keep it: the review pause proposes a real direction
    (services/evidence/hypothesis.py).
    """

    INHIBIT = "inhibit"
    ACTIVATE = "activate"
    DEGRADE = "degrade"
    MODULATE = "modulate"
    RESTORE = "restore"
    UNSPECIFIED = "unspecified"


class EvidenceType(StrEnum):
    ARTICLE = "article"
    BOOK = "book"
    PATENT = "patent"
    CLINICAL_TRIAL = "clinical_trial"
    GENETICS = "genetics"
    OMICS = "omics"
    ABSTRACT = "abstract"
    CONFERENCE = "conference"
    CONSTRAINT = "constraint"  # gnomAD LoF/missense constraint
    FUNCTIONAL_GENOMICS = "functional_genomics"  # CRISPR/RNAi dependency (DepMap)
    EXPRESSION = "expression"  # tissue expression / localization (GTEx/HPA)
    DRUGGABILITY = (
        "druggability"  # protein class + chemistry + curated interactions (UniProt/ChEMBL/DGIdb)
    )
    REGULATORY = "regulatory"  # FDA drug labels + FAERS adverse event signal
    REGULATORY_ELEMENT = "regulatory_element"  # cis-regulatory assay coverage at locus (ENCODE)
    EPIDEMIOLOGY = "epidemiology"  # disease-keyed prevalence/incidence burden (GBD/IHME)
    COMPETITION = (
        "competition"  # disease-keyed drug/trial landscape, any mechanism (OpenFDA/CT.gov)
    )


class LensTopic(StrEnum):
    """Interpretation lenses a free-text literature claim is relevant to.

    Used to route an otherwise-undifferentiated literature claim (``ARTICLE`` /
    ``ABSTRACT`` / ``BOOK`` / ``CONFERENCE``) to the lenses that should reason over
    it. Multi-valued: one claim may serve several lenses (e.g. a knockout-lethality
    claim is both ``BIOLOGY`` and ``SAFETY``). Only these four lenses consume
    literature; commercial/regulatory reason over structured sources instead.
    """

    GENETICS = "genetics"
    BIOLOGY = "biology"
    SAFETY = "safety"
    CLINICAL = "clinical"


class Provenance(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_name: str
    tool_name: str | None = None
    timestamp: datetime
    model_used: str | None = None
    trace_id: str


class CoreClaim(BaseModel):
    """Shared base for every atomic claim / evidence row (the claim substrate).

    The flat ``Evidence`` is the first concrete ``CoreClaim`` — one row per
    retrieved document. Claim extraction produces many ``CoreClaim`` rows per
    document, each carrying an atomic ``claim_text``. All shared entity, provenance,
    direction, and temporal fields live here; source/retrieval fields live on
    ``Evidence`` (and, later, typed extensions own type-specific payload).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_version: Literal["1.0"] = "1.0"
    evidence_id: UUID
    # Provenance pointer to the document this claim was extracted from. None for
    # document-level Evidence rows (which *are* the source); lets reports resolve
    # a claim back to its PMID / NCT / patent / gene source link.
    source_evidence_id: UUID | None = None
    run_id: UUID
    # "target_gene" accepted as a validation alias for backward compat.
    gene: str = Field(validation_alias=AliasChoices("gene", "target_gene"))
    gene_id: str = ""  # Ensembl ID (e.g. ENSG00000012048)
    disease: str
    disease_id: str = ""  # EFO/MONDO ID (e.g. EFO_0000305)
    direction: Direction = Direction.UNSPECIFIED
    # How the claim says the target's activity or amount changed, the claim's own words
    # that say so, and what the change did: to the disease (benefit / harm) or as an
    # adverse effect. ``off_target`` marks an outcome the claim ascribes to something
    # other than the target. A claim's ``direction`` is derived from these in code
    # (services/evidence/claim_effect.py), never chosen by the extractor.
    # ``effect_source`` says where the perturbation came from: the target's drug data
    # ("drug"), the statement of the claim's sentence (schemas/statement.py: a variant's
    # "consequence", "curated" direction or "qtl", a genetic perturbation's "text"), or
    # nowhere ("none"). "claim" marks the extractor's former two fixed-choice fields, on
    # claims of older runs.
    perturbation: ClaimPerturbation = "none"
    effect_basis: str = ""
    outcome: ClaimOutcome = "none"
    off_target: bool = False
    effect_source: Literal["drug", "consequence", "curated", "qtl", "text", "claim", "none"] = (
        "none"
    )
    # A literature claim's sentence in its paper's PubTator passages (0-based, title
    # first), as the extractor numbered it; None when it has none.
    sentence: int | None = None
    # A drug record's relation to the target (labels, FAERS) and the claims built from
    # it; None for records that are not about a drug.
    target_relation: TargetRelation | None = None
    # Causal gene vs the protein a drug binds vs a biomarker vs synthetic-lethal
    # context. None on rows that predate the field, and on records the classifier
    # cannot place; lenses then keep the historical routing.
    evidence_role: EvidenceRole | None = None
    population: str | None = None
    evidence_type: EvidenceType
    claim_text: str = ""  # atomic claim statement; "" for document-level rows
    confidence: float | None = None  # extractor/model confidence in the claim
    # Lens-routing hint for free-text literature claims only. Empty for structured
    # claims (which route by ``evidence_type``) and for document-level Evidence rows.
    # Biology stays the literature catch-all; these tags fan a claim out to
    # genetics/safety/clinical as well.
    topics: list[LensTopic] = []
    availability_date: date | None = None  # source publication date — drives the temporal cut
    provenance: Provenance
    classification: DataClass

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoreClaim:
        """Validate a plain dict and return a frozen instance.

        Round-trips through JSON so that types such as UUID and HttpUrl are
        coerced exactly the same way as over-the-wire deserialisation.
        """
        return cls.model_validate_json(cls.model_validate(data).model_dump_json())


class Evidence(CoreClaim):
    """A retrieved-source claim: the document-level ``CoreClaim``.

    Kept as the single constructable evidence model so every acquisition agent and
    persistence path that builds ``Evidence(...)`` keeps working unchanged. Claim
    extraction adds atomic, typed claims as additional ``CoreClaim`` rows alongside.
    """

    scope: Literal["abstract", "full_text"]
    source: str  # PMID / NCT ID / patent number / etc.
    source_link: HttpUrl | str
    query_used: str | None = None
    artifact_uri: str | None = None  # file:// or s3:// pointer to derived artifact
    extra: dict[str, Any] = {}


def source_fingerprint(
    gene: str,
    disease: str,
    direction: str,
    evidence_type: str,
    source: str,
    *,
    screening_pass: str = "first",
) -> str:
    """64-char hex SHA-256; stable cache key for per-evidence screening verdicts.

    The second pass judges different input (the full-text excerpt), so its verdicts are
    keyed apart from the first pass's; the first-pass key is unchanged.
    """
    key = f"screening|{gene}|{disease}|{direction}|{evidence_type}|{source}"
    if screening_pass != "first":
        key += f"|pass={screening_pass}"
    return hashlib.sha256(key.encode()).hexdigest()[:64]


def lens_fingerprint(
    gene: str,
    disease: str,
    direction: str,
    lens_name: str,
    *,
    schema_version: str,
    inputs: str = "",
) -> str:
    """64-char hex SHA-256; stable cache key for per-lens verdicts.

    ``schema_version`` is the LensVerdict schema version, so verdicts cached under
    an older schema are never served after the schema changes. ``inputs`` is a digest
    of what the lens reads (``lens_input_digest``), so a verdict is only served when
    the lens would see the same evidence, context and prompt.
    """
    key = f"lens|{schema_version}|{gene}|{disease}|{direction}|{lens_name}"
    if inputs:
        key += f"|{inputs}"
    return hashlib.sha256(key.encode()).hexdigest()[:64]


def source_quality_fingerprint(gene: str, disease: str, direction: str) -> str:
    """64-char hex SHA-256; stable cache key for the per-run source-quality map."""
    key = f"source_quality|{gene}|{disease}|{direction}"
    return hashlib.sha256(key.encode()).hexdigest()[:64]
