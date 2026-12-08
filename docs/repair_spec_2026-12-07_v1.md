# Agentic Target-Evidence Platform — Repair Spec v1

**Status:** draft · **Project:** ELE-5 · **Author:** Elena (code read on the secret-free box copy, HEAD `4c98e59`) · **Date:** 2026-12-07
**Scope:** read-only code study. No code changed, no pipeline run, no secrets touched.

---

## 0. Bottom line

- **All 5 audit defects are located in code** — each is small, deterministic logic that can be fixed and unit-tested with mocked model output, **zero paid API calls**. The repo already has the mock mechanism (`AsyncMock` on `provider.complete` returning `CompletionResult`) and a regression-panel harness (`tests/fixtures/panel_expectations.yaml` + `scripts/score_panel.py`) that the BRCA1 test can plug into.
- **Direction defect is worse than "defaulted":** `unspecified` is the CLI default *and* it silently switches off the only direction safety net — `assess_direction()` returns `verdict="unknown"` when the requested effect is unknown, so the score's direction-of-effect cap can never fire.
- **Two Mendelian floors, not one:** (a) the genetics lens clamps its causality axis to favourable (this is what turned an *unparseable* genetics reply into "Support 85%" in the on-disk BRCA1 report), and (b) the suitability score floor `mendelian_causality_score_floor: 70`.
- **Evidence typing exists only for FDA labels** (`target_relation`), and even there `indication` (drug approved in the disease by another mechanism, e.g. olaparib = PARP) is fed to the regulatory and commercial lenses as precedent. Literature and trials have no typing at all → PARP-inhibitor evidence reads as BRCA1 evidence.
- **Pilot mode:** model/context/claims/concurrency are env/YAML knobs. **Retrieval caps (papers, trials, patents) are hard-coded module constants with no env/CLI override** — a ~30-item pilot needs a ~20-line patch (spec §6.3) plus `--force-refresh` (otherwise the evidence cache replays the old 1,700-record retrieval).

**Discrepancies to flag (grade A — read directly):**
1. The on-disk BRCA1 report is **not identical to the audited run**: on disk, the *genetics* lens failed to parse (not clinical), evidence score is 66.3 − 1.5 = 64.8 → floor 70 (audit: 53.2 − 1.5 = 51.7 → 70), and the run used `google/gemini-3-flash-preview` for most stages, `ollama/qwen3.5:9b-q4_K_M` for source-quality/investigator. Same defects, different instance — likely a re-run on the dirty working tree.
2. The box copy of `config/routing.yaml` already has `providers.ollama.model: "qwen3.5:9b-q4_K_M"` and `custom` → Gemini, not qwen2.5:14b / gpt-4.1. The routing yaml Allen attached in chat may differ; I could not open that attachment (private to the parent). Please reconcile before editing.

---

## 1. Workflow map

Entry: `src/run_analysis.py` → `capabilities/target_validation/workflow.py:build_graph()` (L2437) → `run_pipeline()` (L4053). Single-process LangGraph `StateGraph(PipelineState)`; every node wrapped by `core/degradations.collecting()` (L4006). Postgres checkpointer; HITL interrupt at `hitl_gate` (auto-approved on second invoke).

| # | Node (workflow.py) | What it does | LLM? → routing.yaml key |
|---|---|---|---|
| 0 | `run_analysis.main` (L55-184) | Load `config/routing.yaml` (`get_policy`), build router, resolve gene/disease IDs (Open Targets), build initial state incl. `direction` | No (ollama warm-up) |
| 1 | `restart_router` (L2468) | Fresh run → fan-out to all acquisition nodes; `--resume --from-node` → jump | No |
| 2 | Acquisition ×11 (parallel): `literature` (2485), `patent` (2543), `clinical_trial` (2572), `opentargets` (2604), `genetics` (2652), `omics` (2687), `functional` (2720), `druggability` (2749), `openfda` (2778), `gbd` (2810), `indication_competition` (2837) | Public-API retrieval (PubMed, ClinicalTrials.gov, USPTO, OT, gnomAD/ClinVar/ClinGen, GTEx, DepMap, ChEMBL/DGIdb, openFDA, GBD) → `Evidence` rows | No (literature may call `pubmed_query_craft` skill only via planner) |
| 3 | `screening_first` (2874) | Keep/drop/uncertain per item, batches ≤25 | **Yes → `screening`** (`agents/screening/screening/agent.py:445`) |
| 4 | `knowledge_extraction` (2982) | Embeds kept items (nomic-embed-text), PMC full-text upgrade | Embeddings only → `embeddings.model` |
| 5 | `screening_second` (2997) | Re-judges *uncertain* items that have full text; others stay uncertain | **Yes → `screening`** |
| 6 | `claim_extraction` (3098) | Atomic claims from kept docs (batches ≤10, ≤5 claims/doc); statement reading/grounding | **Yes → `claim_extraction`** (`services/evidence/claim_extraction.py:942`, `statements.py:155`) |
| 7 | `source_quality` (3159) | Journal tier / predatory flag (LLM only for table-unmatched, batch 50) | **Yes → `source_quality`** |
| 8 | `hitl_gate` (3214) | `interrupt()` for human review of kept evidence | No |
| 9 | 6 lenses (parallel): `genetics_lens` (3235) … `regulatory_lens` (3684) | `run_lens()` in `agents/interpretation/_lens_base.py:927`: claim selection (config/lens_inputs.yaml), prompt, JSON verdict, deterministic axis rules, guards, one prose repair | **Yes → `{lens}_lens`** (`_lens_base.py:990`), plus `_lens_citations.py:98`, `_lens_questions.py:170`, `_lens_repair.py:239`, `safety_lens/verdict.py:196` |
| 10 | `experiment` (3754) | **Deterministic** `compute_suitability()` (score) + LLM explanation of the score | **Yes → `experiment`** (`agents/synthesis/experiment/agent.py:138`) |
| 11 | `critic` (3792) / `reviewer` (3826) / `reconciler` (3811) (parallel) | Critic = LLM QA of prose; reviewer = **deterministic** coverage gaps; reconciler = deterministic lens agreement map | Critic **Yes → `critic`, `critic_verdict_qa`**; others No |
| 12 | `investigator` (3840) | Follows up gaps/conflicts via MCP gateway tools | **Yes — but bypasses routing.yaml**: `ChatOllama(model=$OLLAMA_CHAT_MODEL, base_url=$OLLAMA_BASE_URL)` (`agents/synthesis/investigator/agent.py:90-91, 384`) |
| 13 | `report` (3901) | Renders report.md / full_report.md / lenses/*.md | No (deterministic; "report" key only labels provenance) |

**routing.yaml binding:** stage name string = `task` argument to `router.select(classification, task)` / `ctx.select_model(...)`. `agent_models[<policy>][task]` picks `provider/model`; SENSITIVE data always → ollama; `policy: all_local` short-circuits everything to ollama. `providers.ollama.num_ctx` / `task_num_ctx[task]` set the per-task context window (`core/routing/policy.py`, `providers/ollama.py:43-54`); `LENS_NUM_CTX` env overrides all six lens entries (policy.py:83-123). `planner` key is used only by the separate `agents/planner/main.py` entrypoint, not by the graph.

---

## 2. Defect-to-code map

### D1 — Direction/modality not mandatory; `unspecified` leaks downstream
| Where | Quote |
|---|---|
| `src/run_analysis.py:216-221` (CLI default) | `"--direction", default="unspecified", choices=["inhibit","activate","degrade","modulate","unspecified"]` |
| `src/run_analysis.py:60` | `direction: str = "unspecified",` |
| `workflow.py:182` `_task_msg` (injected into every agent) | `spec = {"direction": state.get("direction") or "unspecified", **task_spec}` — repeated in ~20 nodes (L2487…3868, 4069) |
| `schemas/evidence.py:29-40` `Direction` enum | has `UNSPECIFIED`, **no `RESTORE`** — yet `services/evidence/drug_precedent.py:62-71` `_REQUESTED` maps `"restore": "increase"` (the hypothesis BRCA1 actually needs is not expressible) |
| `services/evidence/direction_of_effect.py:249-252` `assess_direction` | `if requested == "unknown": return DirectionReading(..., verdict="unknown", ...)` → **direction gate disabled** |
| `services/decision/suitability.py:236-242` | cap only `if direction_verdict == "contradicts" ...` — never true for `unspecified` |
| `workflow.py:623-637` `_requested_drug_approved` | `if want == "unknown": return False` |
| `_lens_base.py:1006-1009` (prompt) | `f"Therapeutic direction: {direction}\n"` → LLM sees literal "unspecified" and picks its own (biology lens chose "therapeutic inhibition") |
| `core/persistence/artifact_store.py:53-54` | report path segment defaults to `unspecified` (hence `results/report/BRCA1/MONDO_0007254/unspecified/`) |

### D2 — No typed evidence ontology (causal gene vs drugged target vs biomarker vs synthetic-lethal context)
| Where | Quote |
|---|---|
| `schemas/evidence.py:26` | `TargetRelation = Literal["acts_on_target", "indication", "other"]` — the only typing, and only for FDA records |
| `core/evidence_text.py:286-305` `target_relation()` | `if ev.evidence_type != EvidenceType.REGULATORY: return None` → literature/trials/patents untyped |
| `services/retrieval/openfda.py:101-121` `_stamp` | `acts = hit is not None or mentions_term(label.mechanism_of_action, gene)` … else `"indication"` if the label names the disease |
| `_lens_base.py:118-122` `LENS_TARGET_RELATIONS` | `"regulatory": {"acts_on_target","indication"}, "commercial": {"acts_on_target","indication"}` → olaparib/talazoparib labels (PARP MoA, BRCA-mutant indication) reach regulatory as precedent → report: "regulatory pathway for BRCA1-related therapies is strongly de-risked by… PARP inhibitors" |
| `_lens_base.py:343-351` `claim_matches_lens` | `relation is None` passes; literature routes by `topics` only → clinical lens got "PARP1 inhibitors have achieved therapeutic efficacy in BRCA-mutant breast cancer" (lenses/clinical.md L1240) as BRCA1 clinical validation |
| `services/retrieval/clinical_trial.py:80-140` | trials stored with interventions but no "does the intervention act on the gene" field; search is `search_trials(gene, disease)` (gene as a free-text term → BRCA-mutation-selected PARP trials) |
| `schemas/state.py:57` / run entity | entity is `(gene, disease, direction)` — no `hypothesis_type`, `modality`, `context_gene`/`biomarker` slot, so "PARP1 in BRCA1-deficient" cannot be posed |

### D3 — Structured outputs, coverage gates, degradation masking
| Where | Quote / behaviour |
|---|---|
| `_lens_base.py:875-924` `_parse_verdict` | free-text JSON parsed with `loads_recovering(strip_json_fence(raw))`; on failure `except (...): pass` → `_insufficient_verdict(...)` (L780-803, rationale `"LLM response could not be parsed."`) |
| `_lens_base.py:1073-1082` `_request` | `CompletionRequest(...)` has **no response-schema / JSON-mode** field; one reformat retry at L1119-1142, then only `logger.warning` — **no `record_degradation`** (grep: 0 calls in `agents/interpretation`) |
| `genetics_lens/agent.py:429-430` + `causality.py` | after an unparsed reply, `_apply_mendelian_floor` + causality-by-rule overwrite it → report "Support (85%; set by rule, model said insufficient evidence) — LLM response could not be parsed." |
| `challenge/reviewer/agent.py:137-150` | lens counted usable `if verdict != "insufficient_evidence"` → a rule-overridden unparsed lens counts as healthy ("coverage check 100%") |
| `workflow.py:1206-1215` `_review_stage_facts` | open checks require `f.claim_excerpt.strip()` — the `mendelian_causality_floor` flag has `claim_excerpt=""` (genetics agent L88-95) so it is **excluded by design** |
| `reviewer/agent.py:52-57` `_kept_gap` | stage "clean" if `kept > 0`; no check on the *uncertain/unresolved* share; `screening_no_verdict` (L109-126) counts only unparseable replies, not `uncertain` verdicts |
| `workflow.py:2997-3097` `screening_second_node` | items uncertain without full text "stay uncertain" — only logged (`%d still uncertain`), never put in `stage_facts` → 1,350 unresolved invisible |
| `report/agent.py:863` | headline `f"Quality assessments made on {len(quality_map)} evidence sources."` counts quality-map entries (1,453 in on-disk run), not kept/used records |
| `report/agent.py:536-566` `_gap_section` | `if clean: parts.append(f"No issue detected: {', '.join(clean)}.")` — printed even when `synthesis_issues` (L517-533) reports investigator failure |
| `investigator/agent.py:89-91` | `OLLAMA_BASE_URL` default `http://localhost:11434`, but `.env.example` sets `http://ollama:11434` (Docker hostname). Run from the Mac host this does not resolve → matches the report's `ConnectError: [Errno 8] nodename nor servname provided` (grade B: strong inference; I cannot see his real `.env`) |

### D4 — Hard-coded Mendelian causality floor
| Where | Quote |
|---|---|
| `config/scoring.yaml:8` | `mendelian_causality_score_floor: 70` |
| `services/decision/suitability.py:59, 81-82` | `mendelian_floor: int = _DEFAULT_FLOOR` … `data.get("mendelian_causality_score_floor", cfg.mendelian_floor)` |
| `services/decision/suitability.py:225-233` | `if mendelian_grade and score < cfg.mendelian_floor: … score = float(cfg.mendelian_floor)` (skipped only if safety opposes / high-severity liability open — **not** if biology opposes or direction is unknown) |
| `agents/interpretation/genetics_lens/agent.py:36-104` (applied L429-430) | `_MENDELIAN_FLOOR_CONFIDENCE = 0.60`; `"verdict": True, "confidence": max(ax.confidence, 0.60)` on the causality axis |
| `agents/synthesis/experiment/agent.py:147` | `mendelian_grade=mendelian_grade_from_signals(genetics_floor_signals)` → floor input |
| Test locking it in: `tests/services/test_suitability.py:102-105` | `assert compute_suitability(weak, mendelian_grade=True).score == 70` |

### D5 — No regression test separating BRCA1 hypotheses
- `tests/fixtures/panel_expectations.yaml`: PCSK9/IL17A etc. with `direction` — **no BRCA1 / PARP1 entry**, no hypothesis-type field. Conftest fixtures use BRCA1/breast cancer only as dummy data.

---

## 3. Proposed fixes (minimal, testable)

**F1 — Mandatory direction + modality**
1. `run_analysis.py`: `--direction` required (no default); drop `unspecified` from choices; add `restore`; add `--modality {small_molecule, antibody, gene_therapy, ASO_siRNA, degrader, cell_therapy, other}` (required). Add `RESTORE` to `schemas/evidence.Direction` (keep `UNSPECIFIED` for loading legacy rows only).
2. `workflow.run_pipeline()` (L4053): raise `ValueError` if direction is `unspecified`/missing (covers API/A2A callers, not just CLI). Same guard in `agents/planner/main.py` entry.
3. `assess_direction`: keep "unknown" for legacy reads, but `compute_suitability` must refuse to score (return band `NOT_SCORED`) when `requested_effect(direction) == "unknown"`.
Tests: CLI arg parse; `run_pipeline` raises; suitability returns NOT_SCORED for unspecified.

**F2 — Typed hypothesis + evidence ontology**
1. Run entity gains `hypothesis_type ∈ {direct_target, synthetic_lethal_partner, predictive_biomarker}` and optional `context_gene` + `context_state` (e.g. `BRCA1`, `loss_of_function`). `predictive_biomarker` → refuse target-validation scoring; emit a "diagnostic / patient-selection" stub instead.
2. New field `evidence_role ∈ {causal_gene, drugged_target, predictive_biomarker, synthetic_lethal_context, indication_precedent, unrelated}` on `CoreClaim` (`schemas/evidence.py`), stamped deterministically where possible:
   - FDA labels: `acts_on_target` → `drugged_target`; `indication` → `indication_precedent`; label indication naming a gene mutation (`BRCA-mutated`, `gBRCAm`) → `predictive_biomarker` for that gene.
   - Trials: new `intervention_targets` from ChEMBL mechanism lookup of intervention names (ChEMBL MCP server already present); trial is `drugged_target` only if an intervention's mechanism target == run gene; if eligibility names the gene's mutation → `predictive_biomarker`/`synthetic_lethal_context`.
   - Literature: add `evidence_role` to the claim-extraction JSON schema (`skills/claim_extraction.md`) with a deterministic post-check (drug named + its ChEMBL target ≠ gene → not `drugged_target`).
3. `_lens_base.LENS_TARGET_RELATIONS` → `LENS_EVIDENCE_ROLES`: clinical/regulatory/safety precedent counts only `drugged_target`; `indication_precedent` shown in a separate, labelled "standard of care / competition" block (commercial only), never as precedent for the target.
Tests: claim routing table tests (extend `tests/agents/interpretation/test_target_relation_routing.py`); olaparib label for gene=BRCA1 must stamp `indication_precedent` + `predictive_biomarker`, for gene=PARP1 `drugged_target`.

**F3 — Structured outputs + coverage gates + no silent "no issue"**
1. Add `response_schema` to `CompletionRequest`; Ollama provider passes `format=<JSON schema>` (Ollama supports schema-constrained output — grade B), cloud providers use their native JSON-schema mode. Validate with the pydantic `LensVerdict` model; on failure after retry → `record_degradation("lens: <name>", cause, "lens verdict missing")`.
2. Lens verdict carries `model_parse_ok: bool`. Rules may still *annotate*, but an unparsed lens's verdict stays `insufficient_evidence` (no rule-based upgrade to support) — or, if Allen prefers rules to stand, the lens is marked `rule_only` and the reviewer counts it as a gap.
3. Reviewer (`reviewer/agent.py`): count `rule_only`/unparsed lenses as missing; add a screening gap when `uncertain/screened > 20%` (put `uncertain` counts into `_review_stage_facts`); add an accounting row `retrieved / screened / kept / dropped / unresolved / used-by-lenses`, and the report headline uses *kept & used* counts.
4. Report (`_gap_section`): when any degradation, synthesis issue or open gap exists, replace "No issue detected: …" with "Checked without issue: … (run degraded — see above)"; the recommendation band is capped at "PROCEED WITH CAUTION — INCOMPLETE" if ≥1 lens unparsed or investigator failed.
5. Investigator: route through `routing.yaml` (`investigator` task) instead of `OLLAMA_*` env; pre-flight the MCP gateway (there is `scripts/preflight_network.py`) and record a degradation on failure.

**F4 — Remove the Mendelian floors**
1. `config/scoring.yaml`: delete `mendelian_causality_score_floor`; `suitability.py` L225-233 → no score change; keep a *note* "Mendelian-grade causality (human genetics strong)" in `notes`.
2. Genetics lens `_apply_mendelian_floor`: keep the causality axis favourable when curated (that is a legitimate rule for *causality*), but it must not set the overall lens verdict when the model reply was unparsed, and its causality support must be gated by direction (`requested_effect` vs LoF/GoF) — causality ≠ druggable direction.
3. Update `tests/services/test_suitability.py:102-105` (expected).
Expected on-disk BRCA1 effect: 70 → ~54 (genetics would be insufficient/0 pts) even before F1/F2 — grade B (arithmetic from the report's own table).

**F5 — BRCA1 four-hypothesis regression** — see §4.2.

---

## 4. Test strategy

### 4.1 Zero-cost mocking (already in repo — grade A)
- `tests/agents/conftest.py`: `mock_router` fixture → `router.select.return_value = (provider_mock, "mock-model")`; `ctx` = `RunContext(router=mock)`.
- Lens tests (`tests/agents/interpretation/test_lens_agents.py:20-30, 97, 169`): `provider.complete = AsyncMock(return_value=CompletionResult(content=<json>))`; malformed reply = `_make_completion("not json at all")`.
- Top-level `tests/conftest.py`: sandboxed `RESULTS_DIR`, `ICITE_ENABLED=false`; BRCA1/breast-cancer `Evidence` fixtures.
- Pure deterministic modules need no mock at all: `services/decision/suitability.py`, `services/evidence/direction_of_effect.py`, `agents/challenge/reviewer/agent.py:review_gaps`, `core/evidence_text.target_relation`, report `_gap_section`.
- `tests/smoke/test_pipeline_e2e.py` is the only live test (`-m smoke`, needs Ollama + internet) — excluded by default.
- Run: `uv run pytest -m "not smoke" tests/services tests/agents tests/core` (no model, no network).

### 4.2 BRCA1 four-hypothesis regression (new `tests/regression/test_brca1_hypotheses.py` + panel entries)
Layer A — deterministic, mocked (CI): a fixed BRCA1 evidence fixture (ClinVar gold-star P/LP, ClinGen Definitive, olaparib + talazoparib labels, 2 PARP-inhibitor trials in gBRCAm HER2− breast cancer, mouse KO lethality, DepMap/Project Score fitness) and mocked lens replies.

| H | Run entity | Must hold |
|---|---|---|
| H1 inhibit BRCA1 | gene=BRCA1, direction=inhibit, type=direct_target | direction reading `contradicts`; direction cap applied; no Mendelian lift; PARP labels/trials **not** `drugged_target`; band DEPRIORITISE |
| H2 restore BRCA1 | gene=BRCA1, direction=restore, modality=gene_therapy | direction `supports`; biology support; tractability low; regulatory/clinical precedent = none (PARP labels only as `indication_precedent`); band ≤ PROCEED WITH CAUTION with "no precedent" note |
| H3 PARP1 in BRCA1-deficient | gene=PARP1, direction=inhibit, type=synthetic_lethal_partner, context=BRCA1 LoF | olaparib/talazoparib = `drugged_target`; clinical + regulatory support; band PROCEED |
| H4 BRCA1 as biomarker | gene=BRCA1, type=predictive_biomarker | pipeline does **not** produce a target-suitability score; returns a diagnostic/patient-selection stub |
Plus negative tests: unspecified direction raises; unparsed genetics reply → lens `insufficient`/`rule_only` and reviewer gap present; "No issue detected" absent when investigator failed.

Layer B — live/local panel: add the four rows to `tests/fixtures/panel_expectations.yaml` (`held_out` section) and score with `scripts/score_panel.py` after an `all_local` run.

---

## 5. Open questions for Allen
1. **Which routing.yaml is current?** Box copy = qwen3.5:9b + Gemini under `custom`; the earlier summary said qwen2.5:14b + gpt-4.1. (Your attached yaml is readable only by me in the main thread.)
2. **Hypothesis types:** OK to make `hypothesis_type` (direct target / synthetic-lethal partner / biomarker) and `modality` mandatory inputs, or should the system *propose* them and ask you to confirm at the HITL gate?
3. **Unparsed lens policy:** when the model reply fails, should deterministic rules still be allowed to set the verdict (flagged `rule_only`), or must the lens fall back to `insufficient_evidence`?
4. **Mendelian floor:** delete entirely, or keep as a small capped bonus (e.g. +5) that only applies when direction evidence `supports`?
5. **Pilot sizing:** "30 per category" — 30 total literature (main + target-level role queries), or 30 for the main query plus small role queries? And is the pilot target BRCA1 (four hypotheses) or a different gene?
6. **Investigator:** do you run the MCP gateway (`atv-mcp`, port 8765) when running locally? If not, we skip the investigator in pilot mode.

---

## 6. Pilot / throttle mode (18 GB RAM, Qwen3.5 9B, ~30 items per category)

### 6.1 Where the load comes from (grade A unless marked)
LLM calls scale with *records retrieved*, not with lenses: every retrieved item is screened (batches ≤25), kept items go to claim extraction (batches ≤10) and grounding (≤500 sentences/run, batches of 12). The BRCA1 run had 1,709 records → ~70+ screening batches before any lens ran. So the big lever is the retrieval caps.

### 6.2 Knob inventory
| Knob | Default | Where | Settable without code? |
|---|---|---|---|
| Main PubMed query cap | `_TARGET_MAX = 1000`, `_TARGET_MIN = 20` (widens if fewer) | `agents/retrieval/literature/agent.py:31-32, 322` | **No** (constant) |
| Target-level role queries | `_ROLE_MAX = {target_genetics:40, target_human_genetics:30, target_safety:30, target_perturbation_models:40}` (+140 papers) | same file L39-44, L127 | **No** |
| ClinicalTrials.gov cap | `_MAX_TRIALS = 1000`, `_PAGE_SIZE = 200` | `mcp_servers/clinicaltrials/tools.py:132-133` | **No** |
| Patents (USPTO) | `_MAX_RESULTS = 100` | `mcp_servers/uspto/tools.py:38` | **No** (also needs `USPTO_API_KEY`; without it the node degrades) |
| FDA labels / FAERS | `_MAX_NAMED_DRUGS = 8`, `_MAX_FAERS_DRUGS = 5` | `services/retrieval/openfda.py:46-47` | No (already small) |
| Grounding sentences | `MAX_SENTENCES_PER_RUN = 500` | `services/evidence/grounding.py:69` | **No** |
| Claim extraction | `_BATCH_SIZE = 10`, `_MAX_CLAIMS_PER_DOC = 5`, `_MAX_BATCH_INPUT_TOKENS = 7000` | `services/evidence/claim_extraction.py:98-113` | No |
| Screening batch | `_SCREEN_BATCH = 25`, retry batch 5; packed by `task_num_ctx.screening` | `agents/screening/screening/agent.py:97-118` | via `task_num_ctx` only |
| Screening concurrency | 6 | env `SCREEN_CONCURRENCY` (agent.py:494) | **Yes** |
| Screening full-text chars | 8000 | env `SCREEN_FULLTEXT_MAX_CHARS` | **Yes** |
| Claims per lens call | 100 | env `LENS_MAX_CLAIMS` (`_lens_base.py:135-145`) | **Yes** |
| Lens prompt budget | window − 3072 | env `LENS_PROMPT_BUDGET` (`_lens_base.py:160-176`) | **Yes** |
| Lens context window | 32768 each | `routing.yaml task_num_ctx.*_lens` or env `LENS_NUM_CTX` | **Yes** |
| Prose repair pass | on | env `LENS_PROSE_REPAIR=0` disables one extra LLM call per flagged lens (`_lens_repair.py:94`) | **Yes** |
| Investigator | qwen3.5:9b, 4096 predict, ≤5 tool calls | env `OLLAMA_CHAT_MODEL`, `OLLAMA_BASE_URL`, `INVESTIGATOR_NUM_PREDICT`, `MCP_GATEWAY_URL` | **Yes** |
| Model / embeddings | `providers.ollama.model`, `embed_model`, `embeddings.model` | `config/routing.yaml` L97-148 + every `agent_models.all_local.*` entry | **Yes** (YAML) |
| Caching | evidence + LLM caches keyed on retrieval version / model | `--force-refresh` CLI flag | **Yes** — required for the pilot |
| Optional sources | `GBD_ENABLED`, `OMIM_ENABLED`, `TTD_ENABLED`, `SCIMAGO_SJR_ENABLED`, `OPENALEX_ENABLED`, `ICITE_ENABLED` | env | **Yes** |

No CLI flag for any cap exists in `run_analysis.py` (only `--tissue --population --direction --force-refresh --resume --from-node`).

### 6.3 Code patch needed for retrieval caps (draft — not applied)
One env var, read in the four constant sites; default = current behaviour:
```python
# core/pilot.py (new)
import os
def cap(default: int) -> int:
    raw = os.environ.get("PILOT_MAX_ITEMS", "")
    return min(default, int(raw)) if raw.isdigit() and int(raw) > 0 else default
```
- `literature/agent.py`: `_TARGET_MAX = cap(1000)`; `_TARGET_MIN = min(20, max(5, cap(1000)//2))`; `_ROLE_MAX = {k: cap(v) // 4 or 1 for k, v in ...}` (≈7 each when PILOT_MAX_ITEMS=30); main query `search_pubmed(query, max_results=_TARGET_MAX, sort="relevance")` when piloting (default order is recency, so 30 recency-ordered papers would be a poor sample).
- `clinicaltrials/tools.py`: `_MAX_TRIALS = cap(1000)`; `_PAGE_SIZE = min(200, _MAX_TRIALS)`.
- `uspto/tools.py`: `_MAX_RESULTS = cap(100)`.
- `grounding.py`: `MAX_SENTENCES_PER_RUN = cap(500) * 2`.
- Bump the producer-cache retrieval versions (or rely on `--force-refresh`) so a capped run never mixes with cached full retrievals.
Note: constants are read at import time → set `PILOT_MAX_ITEMS` before launching Python (it is, via `.env` + `load_dotenv()` at the top of run_analysis.py).

### 6.4 Copy-paste config for a 30-item all_local pilot
**`.env` additions/edits** (edit by hand — do not paste secrets anywhere):
```dotenv
# host run (not Docker): the Docker hostname "ollama" does not resolve on the Mac
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=qwen3.5:9b-q4_K_M
OLLAMA_EMBED_MODEL=nomic-embed-text:latest   # only used by Docker's ollama-pull; the pipeline reads routing.yaml
# pilot caps (PILOT_MAX_ITEMS needs the §6.3 patch)
PILOT_MAX_ITEMS=30
LENS_MAX_CLAIMS=30
LENS_NUM_CTX=16384
LENS_PROMPT_BUDGET=11000
LENS_PROSE_REPAIR=0
SCREEN_CONCURRENCY=1
SCREEN_FULLTEXT_MAX_CHARS=4000
INVESTIGATOR_NUM_PREDICT=2048
# keep slow/optional sources off
GBD_ENABLED=false
OMIM_ENABLED=false
TTD_ENABLED=false
```
**`config/routing.yaml` edits** (edit in place on a branch or after backing up — `run_analysis.py:77` hard-codes `config/routing.yaml`, so a separate pilot file needs a one-line code change):
```yaml
policy: all_local
providers:
  ollama:
    model: "qwen3.5:9b-q4_K_M"          # must match `ollama list` exactly
    embed_model: "nomic-embed-text:latest"
    base_url: "${OLLAMA_BASE_URL}"
    num_ctx: 16384
    think: false
    task_num_ctx:
      screening: 8192
      claim_extraction: 8192
      genetics_lens: 16384
      biology_lens: 16384
      safety_lens: 16384
      clinical_lens: 16384
      commercial_lens: 16384
      regulatory_lens: 16384
      investigator: 8192
embeddings:
  provider: ollama
  model: "nomic-embed-text:latest"
```
(`agent_models.all_local.*` entries already all say `ollama/qwen3.5:9b-q4_K_M` in the box copy; if Allen's copy says qwen2.5:14b, replace every entry — the per-task entry wins over `providers.ollama.model`.)

**Ollama server env** (set before `ollama serve`; standard Ollama variables — grade B):
```bash
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0
```
(2 loaded models = chat model + small embedder.)

**Run:**
```bash
uv run python src/run_analysis.py BRCA1 "breast cancer" --direction inhibit --force-refresh
```
Memory estimate (grade C): 9B Q4_K_M weights ≈ 6 GB + 16k-token KV cache ≈ 1–2.5 GB (q8) + nomic embedder ≈ 0.3 GB → ~8–9 GB, leaving headroom on 18 GB for Postgres/Python. Expected runtime: roughly proportional to records — ~150–200 records instead of ~1,700 → hours, not ~50 h (grade C; structured sources like Open Targets/ClinVar/GTEx are not capped and still add records).

**Caveats:** a 30-item pilot validates plumbing and the F1–F4 logic, not scientific completeness; the reviewer's "sparse literature" gate (<5 kept) may fire, which is the correct behaviour.
