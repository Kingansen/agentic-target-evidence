# Agentic Target Evidence

|              |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Testing**  | [![CI](https://github.com/athril/agentic-target-evidence/actions/workflows/ci.yml/badge.svg)](https://github.com/athril/agentic-target-evidence/actions/workflows/ci.yml) [![codecov](https://codecov.io/gh/athril/agentic-target-evidence/branch/main/graph/badge.svg)](https://codecov.io/gh/athril/agentic-target-evidence)                                                                                                                                                                                                                                                                        |
| **Containers** | [![mcp-servers](https://img.shields.io/badge/ghcr.io-mcp--servers-2496ED?logo=docker&logoColor=white)](https://github.com/athril/agentic-target-evidence/pkgs/container/agentic-target-evidence%2Fmcp-servers) [![mcp-gateway](https://img.shields.io/badge/ghcr.io-mcp--gateway-2496ED?logo=docker&logoColor=white)](https://github.com/athril/agentic-target-evidence/pkgs/container/agentic-target-evidence%2Fmcp-gateway) [![agents-knowledge](https://img.shields.io/badge/ghcr.io-agents--knowledge-2496ED?logo=docker&logoColor=white)](https://github.com/athril/agentic-target-evidence/pkgs/container/agentic-target-evidence%2Fagents-knowledge) [![agents-reasoning](https://img.shields.io/badge/ghcr.io-agents--reasoning-2496ED?logo=docker&logoColor=white)](https://github.com/athril/agentic-target-evidence/pkgs/container/agentic-target-evidence%2Fagents-reasoning) [![report-agent](https://img.shields.io/badge/ghcr.io-report--agent-2496ED?logo=docker&logoColor=white)](https://github.com/athril/agentic-target-evidence/pkgs/container/agentic-target-evidence%2Freport-agent) [![planner](https://img.shields.io/badge/ghcr.io-planner-2496ED?logo=docker&logoColor=white)](https://github.com/athril/agentic-target-evidence/pkgs/container/agentic-target-evidence%2Fplanner) [![chat](https://img.shields.io/badge/ghcr.io-chat-2496ED?logo=docker&logoColor=white)](https://github.com/athril/agentic-target-evidence/pkgs/container/agentic-target-evidence%2Fchat) |
| **Tooling**  | [![Python](https://img.shields.io/badge/python-3.12+-blue?logo=python&logoColor=white)](https://www.python.org/) [![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue)](https://mypy-lang.org/)                  |
| **Stack**    | [![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph) [![MCP](https://img.shields.io/badge/MCP-data%20layer-000000)](https://modelcontextprotocol.io/) [![Langfuse](https://img.shields.io/badge/Langfuse-tracing-2563EB)](https://langfuse.com/) [![Postgres](https://img.shields.io/badge/Postgres-checkpointing-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)                                                             |
| **Meta**     | [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE) [![Contributions welcome](https://img.shields.io/badge/Contributions-welcome-brightgreen.svg)](CONTRIBUTING.md) [![Code of Conduct](https://img.shields.io/badge/Code%20of%20Conduct-Contributor%20Covenant-blue.svg)](CODE_OF_CONDUCT.md)                                                                                                                                                                                                                                                                                                                                                      |

A multi-agent system that gathers and interprets evidence on whether a gene is a viable
drug target for a disease. Given a `(gene, disease, direction)` triple — e.g. `BRCA1`,
*breast cancer*, `inhibit` — it retrieves evidence from ~two dozen biomedical sources,
screens and interprets it through **six independent lenses** (genetics, biology, safety,
clinical, commercial, regulatory), and produces a provenanced **dossier**: a consensus
verdict, a single 0–100 suitability score, per-lens narratives, and a categorized,
link-rich evidence list.

Every source connector — DepMap, gnomAD, ClinicalTrials.gov, OpenTargets, PubMed, FAERS, and
~20 more — lives once under [src/mcp_servers/](src/mcp_servers/) and is consumed two ways:
**in-process** by the pipeline's agents (fast, typed, no protocol tax), or through the
**MCP gateway**, which composes the same connectors into **one MCP server** exposing ~40
read-only tools to any MCP host — Claude Desktop, Claude Code, your own agent — for ad hoc
lookups outside a full run. A bundled **chat assistant** offers the same lookups from a
browser. See [§ MCP gateway & servers](#mcp-gateway--servers) below.

Built on LangGraph (orchestration) + MCP (the data layer), with full tracing (Langfuse +
OpenTelemetry), Postgres-backed checkpointing, and configurable local/cloud LLM routing.

> **Every verdict is LLM-generated over retrieved evidence — a preliminary research aid,
> not ground truth.** It is built to accelerate the evidence-gathering phase of target
> validation, not to replace expert review. See [NOTICE.md](NOTICE.md) for the full
> disclaimer, licenses, and data notices.

> **📄 See it in action:** [**Example dossier — TRPC6 in Focal Segmental Glomerulosclerosis**](docs/examples/report.md).
> A real end-to-end run: consensus verdict, 0–100 suitability score, six per-lens narratives,
> and a link-rich evidence list over 149 kept sources.

---

## Quickstart

```bash
uv sync                  # Python ≥ 3.12, via uv: https://docs.astral.sh/uv/
cp .env.example .env      # fill in any keys you want; most sources are keyless

make up                   # infra + Langfuse + OTEL + the app, as containers
make run GENE=BRCA1 DISEASE="breast cancer"
```

Output lands under `results/report/{gene}/{disease}/{direction}/report.md`. The Langfuse
trace UI is at `http://localhost:3000`. Windows: use `make.bat` instead of `make` — see
[docs/tutorial.md](docs/tutorial.md#2-prerequisites).

Don't want a full run? Ask one-off questions against the same connectors (e.g. *"What's
TRPC6's DepMap dependency score?"*) via the bundled chat UI or Claude Desktop/Code — see
[docs/mcp_tutorial.md](docs/mcp_tutorial.md).

### Model routing

[config/routing.yaml](config/routing.yaml) ships `policy: all_local`. A keyless clone runs
every agent call on local Ollama (`qwen3.5:9b-q4_K_M`). No cloud API key is required.

Cloud reasoning is a local override. The Gemini map is already filled in under
`agent_models.custom` (Gemini 3 Flash for reasoning, local Ollama for source quality)
and copied in [config/routing.custom.example.yaml](config/routing.custom.example.yaml).
To use it, set `policy: custom` in `config/routing.yaml` and put `GOOGLE_API_KEY` in
`.env`. Do not commit the key.

### Pre-built images

`make up` builds all service images locally. Every tagged release also publishes the
same images to GHCR, so you can pull instead of building:

```bash
docker pull ghcr.io/athril/agentic-target-evidence/mcp-servers:latest
docker pull ghcr.io/athril/agentic-target-evidence/mcp-gateway:latest
docker pull ghcr.io/athril/agentic-target-evidence/agents-knowledge:latest
docker pull ghcr.io/athril/agentic-target-evidence/agents-reasoning:latest
docker pull ghcr.io/athril/agentic-target-evidence/report-agent:latest
docker pull ghcr.io/athril/agentic-target-evidence/planner:latest
docker pull ghcr.io/athril/agentic-target-evidence/chat:latest
```

`latest` tracks the most recent release; pin a version instead (e.g. `:v0.1.4`) for
reproducibility. To use these instead of a local build, replace a service's `build:` block
in [docker-compose.yml](docker-compose.yml) with `image: ghcr.io/athril/agentic-target-evidence/<target>:<tag>`.

---

## MCP gateway & servers

Every biomedical source connector lives under [src/mcp_servers/](src/mcp_servers/) as a
self-contained `tools.py` + MCP `server.py` pair — **27 source connectors, ~46 read-only
tools**, spanning **30+ named public sources** (some connector folders bundle more than one
upstream API — see [docs/data_sources.md](docs/data_sources.md)) plus your own internal data:

ChEMBL · ClinGen · ClinicalTrials.gov · ClinVar · DepMap · DGIdb · ENCODE · Expression Atlas ·
GBD (IHME) · GenCC · gnomAD · Google Patents · GTEx · GWAS Catalog · HGNC · HPA · IMPC ·
Monarch Initiative · MONDO · OMIM · OpenAlex · OpenFDA · OpenTargets · Orphanet · Project Score ·
PubMed · SCImago (SJR) · SPOKE · TTD · UniProt · USPTO · internal data (your org's private
tables)

Full per-source details (what each provides, licensing/gating status) in
[docs/data_sources.md](docs/data_sources.md). The
[MCP gateway](src/mcp_gateway/) ([src/mcp_gateway/server.py](src/mcp_gateway/server.py))
dynamically discovers and composes all of them into **one** MCP server, with no
hand-maintained registry — drop a new `src/mcp_servers/<name>/server.py` in and it's mounted
automatically (subject to feature gates; `internal_data` is never mounted).

Three ways to reach it, without running the full pipeline:

| Client | What it is |
|---|---|
| **Chat assistant** | A Gradio chat UI backed by a local Ollama model — `make chat` or see [docs/mcp_tutorial.md](docs/mcp_tutorial.md). |
| **Claude Desktop / Claude Code** | Connect over stdio alongside your other MCP servers. |
| **Any other MCP client** | Call the tools programmatically over HTTP (bearer-token auth via `MCP_GATEWAY_TOKEN`). |

Self-hosting the gateway alone (no pipeline, no other services) is a single container:
`docker run -p 8765:8765 ghcr.io/athril/agentic-target-evidence/mcp-gateway:latest` — it
defaults to HTTP on `0.0.0.0:8765`. Point any MCP client at `http://<host>:8765/mcp`.

To use it from Claude Desktop or Claude Code without cloning the repo, have the client launch
the same image over stdio — add this to `claude_desktop_config.json` (or `.mcp.json`):

```json
{
  "mcpServers": {
    "agentic-target-evidence": {
      "command": "docker",
      "args": ["run", "-i", "--rm", "-e", "MCP_TRANSPORT=stdio",
               "-e", "NCBI_API_KEY", "-e", "USPTO_API_KEY",
               "ghcr.io/athril/agentic-target-evidence/mcp-gateway:latest"]
    }
  }
}
```

Both keys are optional (`-e NAME` with no value forwards it from your environment). The gateway
is also listed in the [official MCP Registry](https://registry.modelcontextprotocol.io) as
`io.github.athril/agentic-target-evidence`.

For all bulk retrieval the pipeline never talks to the gateway — it imports each `tools.py`
directly, keeping the hot path free of protocol overhead. The gateway is a second, additive
surface onto the same connectors, for ad hoc use outside a full run. (The one in-pipeline
gateway client is the synthesis-phase **Investigator** agent, which calls retrieval tools
over MCP to close evidence gaps before the report; it degrades gracefully if the gateway is
down.) For the design — exposure model, security, transports, discovery internals — see
[docs/mcp_gateway.md](docs/mcp_gateway.md); for a step-by-step walkthrough, see
[docs/mcp_tutorial.md](docs/mcp_tutorial.md).

---

## Claude Code plugin: gene profile

The [`gene-profile`](.claude/skills/gene-profile/SKILL.md) skill writes a citation-checked
profile of one gene (biology, genetics, druggability, clinical, safety, commercial/IP,
regulatory, literature) as Markdown, with an optional PDF. Scripts fetch, number and check every source;
the model only writes the prose. It loads automatically inside this repository. To use it in
any other project, install it from this repository's plugin marketplace:

```bash
claude plugin marketplace add athril/agentic-target-evidence
claude plugin install gene-profile@agentic-target-evidence
```

Then ask Claude for a gene profile ("profile TRPC6 in FSGS, with a PDF"), or run `/gene-profile`.
It needs [uv](https://docs.astral.sh/uv/) and network access; the optional PDF needs Chrome
or Chromium. On first use, uv builds the matching release of this package once (a few minutes)
and reuses it afterwards. `NCBI_API_KEY`, `USPTO_API_KEY` and `BIOGRID_ORCS_ACCESS_KEY` (free,
for the CRISPR-screens table) are optional and read from the environment or the project's
`.env`. Each release bumps the plugin together with the
connector code it runs, so `claude plugin update gene-profile@agentic-target-evidence` picks up
connector fixes. Details, layout and evals: [docs/gene_profile.md](docs/gene_profile.md).

---

## Documentation

Full documentation lives in [docs/](docs/README.md). Start there — it has reading paths
for "I just want to run it," "I want to understand the design," and "I want to
contribute." A few entry points:

| Doc | What it covers |
|---|---|
| [docs/README.md](docs/README.md) | **Start here.** Doc set index, full table of documents, and reading paths by goal (run it, understand the design, contribute). |
| [docs/tutorial.md](docs/tutorial.md) | Run an analysis and read the resulting dossier. |
| [docs/mcp_tutorial.md](docs/mcp_tutorial.md) | Ad hoc tool access via the MCP gateway and chat assistant, step by step. |
| [docs/mcp_gateway.md](docs/mcp_gateway.md) | MCP gateway reference: exposure model, security, transports, discovery internals. |
| [docs/gene_profile.md](docs/gene_profile.md) | The `gene-profile` Claude Code skill/plugin: install, how it works, releases, evals. |
| [docs/data_sources.md](docs/data_sources.md) | Every source connector, what it provides, and its licensing/gating status. |
| [docs/restricted.md](docs/restricted.md) | Step-by-step setup for gated sources (OMIM, SCImago, GBD, TTD): API keys, data downloads, verification. |
| [docs/architecture.md](docs/architecture.md) | The full design: pipeline graph, HITL, capabilities, observability. |
| [docs/developers.md](docs/developers.md) | Extension points and conventions for contributing. |
| [docs/faq.md](docs/faq.md) | Nuances and easy-to-get-wrong points, as Q&A. |

---

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for setup, conventions,
and how to submit a change, and [docs/developers.md](docs/developers.md) for extension
points. Please also read our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## License

Apache-2.0. Some data sources carry narrower terms and are gated off by default — see
[docs/data_sources.md](docs/data_sources.md#licensing--commercial-gating) for the reference
table, [docs/restricted.md](docs/restricted.md) for step-by-step setup, and
[NOTICE.md](NOTICE.md) for the full disclaimer and per-source licenses.

---

## Contact

**Patryk Orzechowski, Ph.D.**

[![Email](https://img.shields.io/badge/Email-D14836?style=flat&logo=gmail&logoColor=white)](mailto:patryk.orzechowski@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/patrykorzechowski/)
[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-4285F4?style=flat&logo=google-scholar&logoColor=white)](https://scholar.google.com/citations?user=QVMy3JUAAAAJ&hl=en)
