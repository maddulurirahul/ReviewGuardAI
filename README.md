# 🛡️ ReviewGuard AI

**An AI-powered agentic code reviewer that runs on your own machine.**

ReviewGuard AI uses [Ollama](https://ollama.com/) to run free, local large language models. No paid AI APIs, no API keys, and your code never leaves your computer.

> **Current status: Phase 8 (Final Product Completion) is complete — version 1.0.0.**
> The Streamlit app has **Home, Dashboard, Repository, AI Review, Pasted Code, GitHub PR, Review History, Benchmark, Reports** and **Settings** pages in the sidebar. Phase 8 adds **pasted-code review** (paste source code, pick a language, optionally name the file; code is validated, never executed, and reviewed by the same five-agent pipeline), **GitHub pull request review** (loads an accessible PR's changed files, maps validated findings to exact changed lines, builds a local submission preview first and publishes only after an explicit confirmation checkbox) and **private repository support** (an optional `GITHUB_TOKEN` with `repo` scope is used for private repositories and PRs, never displayed, logged, stored or exported). Phases 1–7 features remain: local Git/GitHub commit comparison, five-agent chunked and quality-filtered reviews, deterministic historical-bug benchmark, local **SQLite** persistence with automatic idempotent saving, JSON/Markdown/offline-HTML reports, a live **Dashboard**, searchable **Review History**, persisted benchmark history, a **Reports** page and safe **Settings**. **Phases 1–8 are complete; v1.0.0 is the final release.**

---

## Table of contents

1. [What Phase 8 includes](#what-phase-8-includes)
2. [What Phase 7 includes](#what-phase-7-includes)
3. [What Phase 6 includes](#what-phase-6-includes)
4. [What earlier phases include (1–5)](#what-earlier-phases-include-15)
5. [Tech stack](#tech-stack)
6. [Requirements](#requirements)
7. [Quick start](#quick-start)
8. [Using the app pages](#using-the-app-pages)
9. [Pasted-code review](#pasted-code-review)
10. [GitHub pull request review and publication gate](#github-pull-request-review-and-publication-gate)
11. [Private repositories and GitHub authentication](#private-repositories-and-github-authentication)
12. [SQLite persistence, schema and recovery](#sqlite-persistence-schema-and-recovery)
13. [Reports: JSON, Markdown and offline HTML](#reports-json-markdown-and-offline-html)
14. [Using the Repository page](#using-the-repository-page)
15. [Using the Benchmark page](#using-the-benchmark-page)
16. [Try it with the demo repository](#try-it-with-the-demo-repository)
17. [Current limitations](#current-limitations)
18. [Configuration](#configuration)
19. [Project structure](#project-structure)
20. [How it works](#how-it-works)
21. [Running the tests](#running-the-tests)
22. [Logging](#logging)
23. [Troubleshooting](#troubleshooting)
24. [Roadmap](#roadmap)

---

## What Phase 8 includes

| Requirement | Status |
| --- | --- |
| Pasted-code input page (`reviewguard/ui/pasted_code.py`) with source text area, language selector (21 languages incl. plain text) and optional file name | ✅ Done |
| Validation before any LLM call: empty/blank input, `MAX_PASTED_CODE_CHARS = 100_000`, `MAX_PASTED_CODE_LINES = 5_000`, overlong file names, path traversal (`..`), unsupported language, blank model — clear `PastedCodeError` messages | ✅ Done |
| `analysis/code_loader.py` normalizes the pasted code, never executes it, and builds a synthetic one-file added-file unified diff so the existing `analyze_diff` → `ReviewContext` → validation → five-agent pipeline yields exact pasted line numbers; base SHA is 40 zeros and target SHA is a SHA-256 content hash | ✅ Done |
| `reviewguard/pasted_review.py` (`run_pasted_code_review`, `PastedReviewResult`) reuses `run_review` with test-file inspection disabled; structured findings keep severity, explanation, evidence, recommended fix, certainty and confidence; pasted reviews are labelled **Pasted code review** (`pasted-code`) and never confused with Git repository reviews | ✅ Done |
| GitHub pull request support in `integrations/github_client.py`: `PullRequestInfo`, `get_pull_request`, paginated `list_pull_request_files`, `get_pull_request_diff`, `pull_request_comparison` (base = PR base commit, target = PR head commit) — GET only | ✅ Done |
| `reviewguard/pr_review.py` runs the existing five-agent pipeline on the PR diff and builds a local `PullRequestReviewPreview` before anything can be submitted; inline comments are mapped only when the finding's file has line-level hunks and the line exists on the requested side (`RIGHT` target / `LEFT` base); unmappable findings stay in the summary body | ✅ Done |
| Safe summary-only fallback: if any changed file lacks line details (binary/large/omitted patch), inline comments are disabled, a warning is shown and every finding is placed in a summary-only body — line locations are never invented; incomplete/empty reviews are clearly labelled | ✅ Done |
| Explicit publication gate: `GitHubClient.publish_pull_request_review(..., confirm=False)` raises `GitHubConfirmationError` before any network call unless `confirm is True`; `publish_pr_review()` requires literal `True`; only `event: "COMMENT"` reviews are allowed; payloads (non-empty body, safe repo-relative paths, positive integer lines, side `LEFT`/`RIGHT`, non-empty bodies) are validated before the POST; the UI requires ticking a confirmation checkbox and never auto-posts | ✅ Done |
| Private repository support through the existing optional `GITHUB_TOKEN`: Bearer auth for all requests, clear 401/403/404/permission/rate-limit messages that mention private-repository/token requirements, token redaction in errors/logs/network failures/`repr`, and tokens are never stored in SQLite, reports, exports, UI or logs | ✅ Done |
| Streamlit **Pasted Code** and **GitHub PR** pages added to navigation while preserving Home, Dashboard, Repository, AI Review, Review History, Benchmark, Reports and Settings pages and the existing Repository workspace | ✅ Done |
| Review-type metadata persisted in existing Phase 7 fields without a schema change (`schema_migrations` remains `[(1, "initial_schema")]`): `repository_source` is `"pasted-code"` or `"github-pr"`; derived `review_type`/`review_type_label` (`repository` / `pasted_code` / `github_pr`); idempotent saving, persistence-failure isolation, Review History and Reports labels and Markdown/HTML `Review type` rows distinguish repository, pasted-code and GitHub PR reviews | ✅ Done |
| No raw pasted source or raw unified diff is stored in SQLite or exported; reports/exports contain only persisted non-secret data with existing escaping; no schema migration, no new dependencies, no paid APIs | ✅ Done |
| Phase 8 tests: pasted-code validation/pipeline/persistence, PR retrieval/private-repo errors/preview/mapping/fallback/confirmation gate/token redaction/persistence/reporting (fake HTTP sessions + scripted LLM only; zero external writes), Phase 8 integration across all three review types, and UI tests for both new pages | ✅ Done |
| Documentation, `.env.example` scopes note, landing page roadmap, version `1.0.0` release | ✅ Done |

**Not included in Phase 8 (on purpose):** approving or requesting changes on a PR (only `COMMENT` reviews may be published), automatic publication, editing or resolving existing GitHub review comments, OAuth/browser sign-in flows, GitHub Enterprise Server, multi-user/remote database servers, executing reviewed code or running tests, and any paid AI service. Automated tests never call real Ollama or GitHub; real publication requires a user to tick the confirmation checkbox with a valid token.

---

## What Phase 7 includes

| Requirement | Status |
| --- | --- |
| Standard-library `sqlite3` storage package (`reviewguard/storage/`) with a normalised schema, primary keys, foreign keys with `ON DELETE CASCADE`, unique constraints, `CHECK` constraints, indexes and versioned migrations | ✅ Done |
| Ten tables: `reviews`, `agent_runs`, `findings`, `rejected_findings`, `quality_decisions`, `review_chunks`, `benchmark_runs`, `benchmark_cases`, `app_settings` and `schema_migrations`; schema version 1 (`initial_schema`) | ✅ Done |
| Default database at `data/reviewguard.db` relative to the project root, configurable with `REVIEWGUARD_DB_PATH` (alias `DATABASE_PATH`), automatic parent-folder creation, injectable/temporary test paths | ✅ Done |
| UTC ISO-8601 timestamps, parameterised SQL, transaction rollback on errors, Pydantic/dataclass validation before writes, short-lived connections for file databases, graceful handling of invalid/corrupt/unavailable database paths | ✅ Done |
| No secrets, tokens, raw diffs or full repository source stored; `app_settings` rejects secret-like keys and reports record only non-secret review settings | ✅ Done |
| Automatic persistence after `run_review()` preserving `COMPLETE`/`PARTIAL`/`FAILED`/`EMPTY` statuses; stable idempotency keys so retries/reruns update instead of duplicating records; persistence failures logged and recorded on `FinalReview.persistence_error` without changing the review outcome | ✅ Done |
| Benchmark runs saved to SQLite alongside the existing atomic JSON result store; `run_id` upsert is idempotent; benchmark persistence failures are shown as a warning without changing the run result | ✅ Done |
| Shared report builder plus JSON, Markdown and self-contained offline HTML renderers for review and benchmark reports (`reviewguard/reporting/`) | ✅ Done |
| JSON report round-trip parsing and validation; Markdown report with executive summary, status, repository/commits, severity-grouped findings, evidence, fixes, rejected findings, quality decisions, agent/chunk status, benchmark metrics, errors and limitations | ✅ Done |
| Offline HTML report with no external JS/CSS/CDN/scripts, escaped untrusted content, print styling and distinct COMPLETE / PARTIAL / FAILED / EMPTY / INCOMPLETE indicators | ✅ Done |
| **Dashboard** page with real SQLite totals, severity counts, latest benchmark metrics, recent reviews/benchmarks, explicit empty state and graceful database-unavailable handling; no fabricated metrics | ✅ Done |
| **Review History** page with parameterised search, repository/status/date filters, sorting, pagination, review detail view and JSON/Markdown/HTML downloads | ✅ Done |
| **Benchmark** page keeps all Phase 6 functionality and adds persisted SQLite history, previous-run comparison for the same dataset/model, persisted case details, metric history and JSON export | ✅ Done |
| **Reports** page selects a persisted review or benchmark run, previews Markdown/JSON/HTML output and offers downloads from the shared reporting modules | ✅ Done |
| **Settings** page shows only safe read-only configuration and mutable non-secret review overrides (model, timeout, chunking, retries, max chunks, minimum confidence, max findings), validates/saves to SQLite, applies overrides on top of env/`.env` fallback and can reset overrides; tokens are never displayed | ✅ Done |
| App navigation extended with Dashboard, AI Review, Review History, Reports and Settings while preserving Home, Repository and Benchmark | ✅ Done |
| Storage, reporting, integration and UI tests use temporary test databases only; production database is refused inside test processes | ✅ Done |
| Version `0.7.0`, updated `.env.example`, `.gitignore`, landing page roadmap and README; Phases 1–7 complete | ✅ Done |

**Not included in Phase 7 (on purpose):** multi-user/remote database servers and real Ollama calls during automated tests. Phase 8 later built on this layer (pasted-code and GitHub PR reviews reuse the same SQLite schema, review-type metadata fields, persistence hook, reports and UI helpers).

---

## What Phase 6 includes

| Requirement | Status |
| --- | --- |
| Deterministic synthetic benchmark dataset with >= 3 historical bug cases: division-by-zero error handling, unsafe shell-command construction and off-by-one indexing (`benchmarks/datasets/local_bug_benchmark.json`) | ✅ Done |
| Deterministic synthetic Git repository with fixed files, author/committer identity and UTC timestamps; rebuild script verifies dataset base/evaluated/fixing SHAs (`benchmarks/build_local_benchmark_repo.py`) | ✅ Done |
| Strict review-input / ground-truth separation: only `repository`, `base_commit` and `target_commit` reach the existing five-agent `run_review()` pipeline; fixing commits, commit titles and ground-truth findings/explanations never enter prompts or review context | ✅ Done |
| Validation of dataset schema, SHA values, line ranges, unique case IDs, commit distinctness and explicit error messages (`benchmarking/dataset_loader.py`) | ✅ Done |
| Canonical SHA-256 dataset fingerprint, relative repository path resolution and reproducibility metadata (app/Python/platform/Git versions, model, non-secret review settings, timestamps and case IDs) | ✅ Done |
| Single-case, selected-case and all-enabled-case benchmark runs through the existing five-agent pipeline with per-case failure isolation and disabled cases reported as skipped (`benchmarking/runner.py`) | ✅ Done |
| Explicit case statuses (`completed`, `incomplete`, `failed`, `skipped`) and run statuses (`complete`, `incomplete`, `failed`): incomplete reviews/failed or skipped cases are excluded from aggregate metrics and never reported as a successful complete run | ✅ Done |
| Transparent, configurable, deterministic one-to-one matching: file/line tolerance, optional category compatibility, token-Jaccard text similarity, best-pair greedy selection and readable per-decision explanations; duplicate predictions are flagged and only extra copies are counted | ✅ Done |
| TP/FP/FN/TN counts, precision, recall, F1 and line-level proxy FPR with documented formulas, zero-denominator rules and limitations (`benchmarking/metrics.py`) | ✅ Done |
| Atomic JSON persistence of every run with history listing, newest-first selection and downloadable canonical JSON (`benchmarking/result_store.py`) | ✅ Done |
| Streamlit **Benchmark** page: dataset overview, case/model selection, execution, metric cards, self-contained HTML bar chart, per-case details/matching explanations/findings, FP/FN summary tables, saved run history and JSON download (`ui/benchmark.py`) | ✅ Done |
| Mocked tests for models, dataset validation, deterministic repository rebuild, matching, metrics, runner statuses/failure isolation/persistence, a real-pipeline leakage proof with a scripted LLM, reproducibility metadata and the Benchmark page (`tests/test_benchmarking.py`, `tests/test_benchmark_ui.py`) | ✅ Done |
| All Phases 1–5 behavior and tests preserved; no paid APIs and no new Python dependencies | ✅ Done |

**Not included in Phase 6 (on purpose):** pull-request comments, live Ollama benchmark runs during automated tests, and any paid AI service. Phase 7 added SQLite persistence and reports without changing the Phase 6 benchmark logic.

---

## What earlier phases include (1–5)

- **Phase 1 — Foundation:** project setup, validated settings from `.env`/environment, rotating logging, Ollama status check and landing page.
- **Phase 2 — Git integration:** local Git repositories and GitHub repositories (public without a token; private with a `GITHUB_TOKEN`) via the REST API, branches, commit history, commit comparison and line-accurate unified diff analysis.
- **Phase 3 — Multi-agent AI review:** five agents in order (Change Understanding → Security Review → Error Handling Review → Test Coverage Review → Final Review) orchestrated with LangGraph, Pydantic validation, diff-checked findings, test-file inspection and an explicit **INCOMPLETE REVIEW** result whenever an agent fails or is skipped. Empty diffs short-circuit to a complete "nothing to review" result.
- **Phase 4 — Large-codebase chunking and recovery:** large diffs are split into overlapping chunks, each chunk runs all five agents independently, incomplete chunks are retried up to `REVIEW_CHUNK_MAX_RETRIES`, skipped chunks beyond `REVIEW_MAX_CHUNKS` are explicit, and findings are merged/deduplicated across chunks with statuses `COMPLETE`, `PARTIAL`, `FAILED` and `EMPTY`.
- **Phase 5 — Review quality and false-positive reduction:** deterministic evidence validation, confidence/severity calibration, minimum-confidence rejection for non-Security findings, Security preservation, duplicate/overlap detection across chunks, maximum-finding cap, explainable `QualityDecision` records and chunk attribution.

---

## Tech stack

| Technology | Purpose |
| --- | --- |
| **Python 3** | Programming language |
| **Streamlit** | Web interface (Home, Dashboard, Repository, AI Review, Pasted Code, GitHub PR, Review History, Benchmark, Reports and Settings pages) |
| **Ollama** | Runs open-source LLMs locally for the status check, AI reviews and benchmark cases |
| **LangGraph** | Orchestrates the five review agents as a state graph (Phase 3) |
| **Pydantic** | Validates model responses, final review models, storage records and report documents |
| **SQLite** (`sqlite3`, standard library) | Local persistence for reviews, findings, benchmark runs and safe setting overrides (Phase 7) |
| **python-dotenv** | Loads settings from a `.env` file |
| **requests** | Talks to Ollama's local HTTP API and GitHub's REST API |
| **Git CLI** | Read-only access to local repositories (`subprocess`, no extra package) |
| **logging** (standard library) | Console and file logging |

Every third-party library used is free and open source. Phase 2 added no new Python dependencies; Phase 3 added `langgraph` and `pydantic`. Phases 4, 5, 6, 7 and 8 add no new dependencies: chunking, quality filtering, benchmarking, SQLite persistence, reports, pasted-code review and GitHub PR review use the standard library plus the existing Pydantic/Streamlit stack.

---

## Requirements

- **Python 3.10 or newer** (tested with Python 3.13.14)
- **Git** installed and available on your `PATH` (tested with Git 2.56.1) — needed for local repositories
- **Ollama** installed and running locally (tested with Ollama 0.40.19) — used by the Home page status check and AI reviews
- At least one Ollama model, for example `llama3.2:1b` (small and fast, good for getting started). The model used for a review can be changed in the AI Review panel or the Settings page without restarting the app, but it must be installed in Ollama.
- Enough RAM for your chosen model (a 1B–3B model is the safest choice on a low-memory machine; reviews call the model five times, once per agent)
- Internet access is only needed when you use a **GitHub** repository or pull request (public ones work without a token; private ones need a `GITHUB_TOKEN`) or publish a PR review
- Windows, macOS or Linux. The commands below use **Windows PowerShell** and the `D:` drive.

---

## Quick start

All commands are run from the project folder. Open PowerShell and go there first:

```powershell
Set-Location D:\ReviewGuardAI
```

### 1. Virtual environment

The virtual environment already exists at `D:\ReviewGuardAI\.venv`. To recreate it on a new machine:

```powershell
python -m venv .venv
```

You can either **activate** it:

```powershell
.\.venv\Scripts\Activate.ps1
```

…or skip activation and call the venv's Python directly (used in the commands below). If PowerShell blocks the activation script, calling `.venv\Scripts\python.exe` directly avoids that problem.

### 2. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Install and start Ollama

1. Download Ollama for free from <https://ollama.com/download> (keep it on `D:` if you can).
2. Start the Ollama server if it is not already running:

   ```powershell
   ollama serve
   ```

3. Download the model configured in `.env` (default `llama3.2:1b`):

   ```powershell
   ollama pull llama3.2:1b
   ```

4. Check that it works:

   ```powershell
   ollama list
   ```

   If you want to use a different model, pull it first (`ollama pull <model>`) and either change `OLLAMA_MODEL` in `.env` or type the installed model name in the **Ollama model for this review** field on the Repository page (or change it on the Settings page).

### 4. Create your `.env` file

A ready-to-use `.env` is already in the project folder. On a new machine, create it from the example:

```powershell
Copy-Item .env.example .env
```

Edit `.env` if your Ollama runs on a different host, you want another model, or you want a different SQLite database path (`REVIEWGUARD_DB_PATH`). See [Configuration](#configuration). `GITHUB_TOKEN` is optional: public repositories work without it; add a token with `repo` scope for private repositories, private pull requests, higher GitHub API limits (5,000 instead of 60 requests per hour) and publishing PR reviews. **Never commit `.env`; it is ignored by git.**

### 5. Run the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit opens **http://localhost:8501** in your browser. Use the **sidebar** to switch between:

- **🏠 Home** — introduction, live **System status** (Ollama reachability, version, response time, configured model), **Re-check connection**, safe current configuration and the roadmap (Phases 1–8 complete, v1.0.0).
- **📊 Dashboard** — totals queried live from SQLite: reviews by status, accepted/rejected findings, quality decisions, severity groups, benchmark run totals, latest benchmark precision/recall/F1/FPR and recent reviews/benchmarks. Empty databases show an explicit empty state instead of invented numbers.
- **📁 Repository** — load a local Git repository or GitHub repository (public or, with a token, private), browse branches and recent commits, compare two commits and inspect the line-accurate diff.
- **🤖 AI Review** — the Repository page workspace including the Phase 3–5 multi-agent review panel; reviews are persisted to SQLite automatically.
- **📝 Pasted Code** — paste source code, choose its language and optional file name, and run the same five-agent review without executing the code. Results are labelled **Pasted code review** and saved to Review History.
- **🔀 GitHub PR** — load an accessible pull request's changed files, run the five-agent review, inspect the local submission preview (inline comments and/or safe summary-only body) and publish only after ticking the explicit confirmation checkbox.
- **🕘 Review History** — search, filter, sort and paginate persisted reviews (including pasted-code and GitHub PR reviews, labelled with their review type); inspect findings, rejected findings, quality decisions, agent/chunk status and download JSON/Markdown/HTML reports.
- **🧪 Benchmark** — run the historical bug benchmark, inspect matching/metrics and saved JSON, plus persisted SQLite history, previous-run comparisons, metric history, case details and JSON export.
- **📄 Reports** — choose a persisted review or benchmark run, preview Markdown/JSON/HTML and download JSON, Markdown or self-contained HTML.
- **⚙️ Settings** — view safe read-only configuration and edit/persist/reset non-secret review setting overrides; tokens are never displayed.

To stop the app, press `Ctrl+C` in the terminal.

> If port `8501` is already in use, choose another port: `... streamlit run app.py --server.port 8502`

The default SQLite database is created automatically at `D:\ReviewGuardAI\data\reviewguard.db` (parent folder included) the first time a page or review uses it. No manual database setup is required.

---

## Using the app pages

### Dashboard

`reviewguard/ui/dashboard.py` calls `get_dashboard_stats()` against SQLite. Every value is a real query result:

- **Reviews:** total, complete, partial, failed; empty-diff reviews are noted separately.
- **Findings and quality:** accepted findings, rejected findings, quality decisions and counts per severity (critical/high/medium/low/info).
- **Benchmarks:** total, complete, incomplete and failed benchmark runs; latest persisted precision, recall, F1 and FPR; TP/FP/FN/TN for the latest run and a warning when the latest run is not complete.
- **Recent reviews / recent benchmarks:** newest persisted rows with status, model and counts.

An empty database shows an informational message and no metric cards. If the database path is invalid or unavailable, the page shows a friendly error and never crashes.

### Review History

`reviewguard/ui/history.py` queries SQLite with parameterised repository methods:

- **Search** across repository, commit SHA, model, summary and finding text.
- **Filters:** repository (distinct repositories seen in SQLite), status (all/complete/partial/failed/empty) and UTC date-from/date-to (`YYYY-MM-DD`).
- **Sort** by started time, status, repository, findings or duration, ascending or descending, with selectable page size (5/10/25/50) and page navigation.
- **Review detail:** status banner (COMPLETE, PARTIAL, FAILED or EMPTY), repository/commit metadata, summary, key risks, recommendations, limitations, errors, findings grouped by severity with evidence and fixes, rejected findings, quality decisions, agent runs and chunk status.
- **Downloads:** JSON, Markdown and HTML reports for the selected persisted review, generated by the same shared reporting modules used by the Reports page.

### Benchmark (persisted history)

The Benchmark page preserves the entire Phase 6 workflow (dataset overview, case/model selection, run execution, metric cards, chart, matching explanations, FP/FN summaries, JSON history selector and download). Below it, **Persisted benchmark history (SQLite)** shows:

- a newest-first table of persisted runs (status, completeness, completed/total cases, TP/FP/FN/TN, precision/recall/F1/FPR) and a metric-history table,
- a selector to inspect any persisted run with an explicit COMPLETE success banner or INCOMPLETE/FAILED warning,
- a **Previous-run comparison** against the previous persisted run for the same dataset and model (metric deltas), or a clear caption when there is no earlier run,
- persisted per-case details (status, ground truth, matches, findings, errors, limitations),
- a gated JSON download for the selected persisted run.

When SQLite has no benchmark runs, only an informational empty-state message is shown (no extra tables or download button), so the Phase 6 UI tests remain valid.

### Reports

`reviewguard/ui/reports.py` builds reports only from persisted SQLite records:

1. Choose **Review report** or **Benchmark report**.
2. Select the persisted review/run (newest records listed first).
3. Review the status summary (COMPLETE / PARTIAL / FAILED / EMPTY for reviews; COMPLETE / INCOMPLETE / FAILED for benchmarks).
4. Preview Markdown (rendered) or JSON/HTML (shown as source in a code block).
5. Download `.json`, `.md` or `.html` using the shared `report_formats()` output.

Database errors, missing records and report-generation errors produce friendly messages instead of crashes.

### Settings

`reviewguard/ui/settings.py` separates:

- **Read-only settings** (from environment/`.env`, never editable here): Ollama host, GitHub token status (**Configured / Not configured — the value is never displayed**), application environment, log level, log folder, benchmark dataset path, benchmark results folder, SQLite database path and version.
- **Mutable non-secret review overrides:** `ollama_model`, `ollama_review_timeout_seconds`, `review_chunk_chars`, `review_chunk_overlap_chars`, `review_chunk_max_retries`, `review_max_chunks`, `review_min_confidence` and `review_max_findings`. Values are validated with the same rules as `.env` configuration, saved transactionally to `app_settings`, and applied over the environment/`.env` base on the next run (`apply_setting_overrides`) — `.env` itself is never edited. **Reset saved overrides** removes persisted values so environment/`.env` values apply again.

If SQLite is unavailable the read-only configuration is still shown, persisted overrides are reported as unreadable and saving/resetting shows an error instead of crashing.

### AI Review / Repository

Both sidebar entries open the Repository workspace (`render_repository_page`), which includes the Phase 3–5 AI Review panel after a commit comparison. See [Using the Repository page](#using-the-repository-page).

### Pasted Code

`reviewguard/ui/pasted_code.py` renders a source text area, a **Language** selector (plain text by default plus common languages such as Python, JavaScript, TypeScript, Java, C#, C/C++, Go, Rust, PHP, Ruby, SQL, Bash, PowerShell, HTML, CSS, JSON, YAML, Markdown and Dockerfile), an optional **File name** (for example `handler` → `handler.py`) and an editable Ollama model. Clicking **Run pasted-code review**:

1. Validates the model name and the pasted input before any model call (empty/blank input, more than 100,000 characters or 5,000 lines, invalid/overlong file names, path traversal). Validation errors appear in red and no LLM call is made.
2. Builds a synthetic added-file comparison locally and runs the existing five-agent pipeline; test-file inspection is disabled because there is no repository. **The pasted code is never executed.**
3. Displays the standard review panel (completion/incomplete banner, findings with severity, explanation, verified evidence and recommended fix), an explicit **Review type: Pasted code** banner, file/language/line metadata and synthetic hashes note.
4. Saves the review automatically to SQLite with source `pasted-code` (persistence failures are shown as a warning without hiding the result). See [Pasted-code review](#pasted-code-review).

### GitHub PR

`reviewguard/ui/github_pr.py` loads a pull request, runs the local review and manages the publication gate:

1. Enter a repository URL (`https://github.com/owner/repo` or `owner/repo`) and pull request number, then click **Load pull request**. The page shows PR number/title, author, state, base/head branches, changed files, added/removed line counts and URL, or a clear redacted error for invalid URLs, 401/403/404, rate limits, network failures or unavailable repos.
2. Click **Run AI review for this pull request**. The existing five-agent pipeline runs on the PR's changed files (authenticated for private repositories when `GITHUB_TOKEN` is configured). Review results are labelled **GitHub pull request review** and saved to Review History.
3. A **GitHub submission preview (not published)** is always shown first: the summary body, any inline comments (path, line, side), unmapped findings and warnings. If any changed file lacks line-by-line details, a yellow warning explains that inline comments were disabled and every finding is placed in the summary-only body — line locations are never invented.
4. Publishing is optional and never automatic: tick the **I have reviewed this preview and confirm…** checkbox, then click **Publish review to GitHub**. Without the checkbox, clicking publish shows an error and sends nothing. A confirmed publish sends one `COMMENT` review (summary body + inline comments) and shows the returned review link; clicking publish again for the same preview does not post a duplicate. Errors are shown with the token redacted. See [GitHub pull request review and publication gate](#github-pull-request-review-and-publication-gate).

---

## Pasted-code review

Pasted-code review lives in two small modules that reuse the existing review engine:

- **`reviewguard/analysis/code_loader.py`** — validates and normalizes the input (`PastedCodeError`), maps language aliases to canonical keys/extensions, sanitizes the optional file name (rejects `..` and overly long names; characters outside letters, digits, `.`, `_`, `-` become `_`), and turns the lines into a synthetic unified diff for one added file (`@@ -0,0 +1,N @@`). The comparison's base SHA is 40 zeros and its target SHA is a SHA-256 hash of language + path + content, so retrying the same pasted code and model produces the same idempotency key. Raw source appears only inside the transient comparison sent to the review agents; it is not stored in SQLite metadata or reports.
- **`reviewguard/pasted_review.py`** — `run_pasted_code_review()` validates (no LLM call on invalid input), builds the synthetic comparison and calls the existing `run_review()` with `include_test_inspection=False` and a `RepositoryInfo(name=<file>, source="pasted-code", location="")`. The existing validation, quality layer, chunking, status handling, persistence hook and failure isolation all apply unchanged; findings carry exact pasted line numbers.

**Limits and safety:** at most 100,000 characters, 5,000 lines and 200 characters in the file name/label; input is handled as plain text only, never executed, compiled, imported or written to disk; the review agents see the pasted code as diff text and all findings are evidence-checked against those lines just like a repository review. A pasted-code review is stored with `repository_source = "pasted-code"`, a derived `review_type = "pasted_code"` / label `Pasted code review`, and reports include `Review type: Pasted code review`. Missing Tests findings reflect the static diff only (no test files are inspected); a finding about missing tests is therefore limited by the usual test-inspection downgrade rules.

---

## GitHub pull request review and publication gate

**Retrieval (`integrations/github_client.py`):** the existing `GitHubClient` adds GET-only methods: `get_pull_request(number)` (metadata: number, title, state, URL, author, base/head refs and SHAs, draft/merged, change counts, timestamps, body), `list_pull_request_files(number)` (paginated, filters non-file entries), `get_pull_request_diff(number)` (reuses `github_files_to_unified_diff`; files without a `patch` get a header only, with no invented hunk lines) and `pull_request_comparison(number)` (returns the `PullRequestInfo` plus a `CommitComparison` whose base is the PR base commit and target is the PR head commit, with the standard `DiffAnalysis`). A PR-number validator rejects invalid numbers before any request.

**Review (`reviewguard/pr_review.py`):** `run_pull_request_review(client, number, settings=..., model=..., llm=..., include_test_inspection=True, ...)` fetches the PR and changed files, runs the same five-agent pipeline (`run_review`) and builds a local `PullRequestReviewPreview` via `build_pr_review_preview()`:

- **Inline mapping:** each finding becomes an inline comment only if its file has line-level hunks and its line exists in the diff on the requested side (`RIGHT` for target lines, `LEFT` for base lines). Inline comment bodies are plain Markdown containing title, category, severity, certainty, confidence, description, fenced code evidence and recommended fix.
- **Unmapped findings:** findings whose file/line is not in the diff (or whose side/line is not attachable) are listed in the summary body under **Findings not attached inline** with their location text — no line location is ever invented.
- **Safe fallback:** if any changed file has no line-level details (`files_without_line_details`, e.g. binary or large files with omitted patches), `fallback_to_summary=True` disables inline comments entirely and puts every finding in the summary-only body with a visible warning.
- **Incomplete reviews:** when the underlying review is not complete, the preview body starts with a bold **INCOMPLETE REVIEW** notice listing failed/skipped agents, so an incomplete result is never mistaken for a full review.
- **No side effects:** building a preview makes zero HTTP requests. `run_pull_request_review` performs GET requests only and never posts anything.

**Explicit confirmation gate and publication:** `GitHubClient.publish_pull_request_review(number, *, body, comments, event="COMMENT", commit_id=None, confirm=False)` is the only method that performs a POST (`POST /repos/{owner}/{repo}/pulls/{number}/reviews`). Unless `confirm is True` (the literal boolean `True`), it raises `GitHubConfirmationError` before any network call. `publish_pr_review(client, preview, confirm=False)` has the same gate. Before the request it validates the PR number, non-empty summary body, event restricted to `"COMMENT"` (never `APPROVE` or `REQUEST_CHANGES`), and every inline comment (safe repository-relative path with no `..`, positive non-boolean integer line, side `LEFT` or `RIGHT`, non-empty body). The confirmed payload sets `event: "COMMENT"`, `commit_id` (the preview's head SHA when available), `body` and `comments`. Errors are typed (`GitHubApiError`, `GitHubRateLimitError`, `GitHubNotFoundError`, `GitHubNetworkError`), redacted and never retried; the UI never automatically retries or publishes.

---

## Private repositories and GitHub authentication

- Authentication reuses the existing optional `GITHUB_TOKEN` setting from environment/`.env` (never edited by the app). All GitHub requests send `Authorization: Bearer <token>` when a token is configured; without one, public repositories remain accessible unauthenticated.
- **Required token access:** a GitHub token with `repo` scope (or fine-grained equivalent read access to contents/pull requests, plus pull-request write permission to publish reviews). Private repositories and their pull requests are only visible when the token belongs to an account with access.
- **Clear errors:** HTTP 401 says a `GITHUB_TOKEN` is required for private repositories while public repositories work without one (without a token), or that the token is invalid/expired and needs `repo` scope (with a token); HTTP 403 distinguishes rate limits from missing permissions/scope and explains that private repositories need `'repo'` access; HTTP 404 explains that the repository/PR was not found, mentions private repositories requiring a `GITHUB_TOKEN` (without a token) or suggests checking token validity, expiry and `'repo'` access (with a token).
- **No credential leaks:** tokens are redacted from API error details and network error messages (`[REDACTED]`), never logged (including client `__repr__`, which shows only `authenticated=True/False`), never stored in SQLite or reports/exports, and never rendered in the UI (the page shows only “configured (value is never displayed)” or “not configured”). Tests assert token absence in error strings, logs, SQLite bytes, report formats and rendered UI text.
- `.env` is never read or modified by tests or at runtime beyond the existing `load_dotenv(..., override=False)` behavior; no credentials are hardcoded anywhere.

---

## SQLite persistence, schema and recovery

### Location and configuration

- Default path: `<project root>/data/reviewguard.db` (`D:\ReviewGuardAI\data\reviewguard.db`).
- Configure with `REVIEWGUARD_DB_PATH` in `.env` or the environment; `DATABASE_PATH` is accepted as an alias. Relative paths resolve from the project root (`D:\ReviewGuardAI`); absolute paths are used as given. `.env.example` includes `REVIEWGUARD_DB_PATH=data/reviewguard.db`.
- Parent folders are created automatically when a file database is first opened. For tests, pass a temporary path or `:memory:` through `Settings.database_path` / `Database(path)`.
- **Test safety guards:** `Database`/`open_database()` and `load_effective_settings()` refuse to open the default production database inside a test process (`is_test_process()`), and implicit persistence hooks skip production-DB writes in tests. `Settings(app_env="testing")` with no `database_path` resolves to an in-memory database. All automated tests use temporary databases only.
- Connections are short-lived for file databases (opened and closed per operation); an in-memory database keeps one shared connection per `Database` instance and closes it on `close()`/`__del__`.
- Every connection enables `PRAGMA foreign_keys = ON` and a busy timeout. SQL is always parameterised. Timestamps are UTC ISO-8601 strings.

### Ten tables (schema version 1)

| Table | Purpose and key relationships |
| --- | --- |
| `reviews` | One row per persisted review. PK `review_id`; unique `idempotency_key`; repository source/name/location, base/target commit SHAs and metadata, model, `status` (`complete`/`partial`/`failed`/`empty`), `complete`, `empty_diff`, summary, key risks, recommendations, category counts, limitations, failed/skipped agents, errors, understanding, inspected test files, test-inspection flag, duplicate/rejected/quality-rejected/trimmed counts, duration, non-secret settings JSON, `started_at`, `completed_at`, `created_at`. No raw diff is stored. |
| `agent_runs` | Child rows of `reviews` (`review_id` FK `ON DELETE CASCADE`, unique `(review_id, position)`): agent name, status (`completed`/`failed`/`skipped`), duration and detail. |
| `findings` | Accepted findings for a review (`review_id` FK cascade, unique position and `finding_id`): category, title, description, file path, line, side, base/target line, severity, confidence, certainty, code evidence, recommended fix, source agent and source chunk. |
| `rejected_findings` | Rejected findings for a review (FK cascade): title, file, line, category, stage, reason, source agent and chunk index. |
| `quality_decisions` | Phase 5 quality decisions for a review (FK cascade): stage, action, original/adjusted values, explanation, field, kept location and source attribution. |
| `review_chunks` | Phase 4 chunk runs for a review (FK cascade): index, status (`completed`/`partial`/`failed`/`skipped`), attempts, files, line ranges, char count, truncated flag, counts, duration, agent runs/errors/retry errors. |
| `benchmark_runs` | One row per persisted benchmark run. PK `run_id` (upsert): dataset metadata/fingerprint/path, model, status (`complete`/`incomplete`/`failed`), `complete`, TP/FP/FN/TN, precision/recall/F1/FPR, metrics/config/reproducibility/errors/limitations JSON, timestamps, duration, saved JSON path and persistence error. |
| `benchmark_cases` | Child rows of a benchmark run (`run_id` FK cascade, unique position and `case_id`): case metadata, status (`completed`/`incomplete`/`failed`/`skipped`), counts/metrics, matching/findings/rejected details, review summary/status, ground-truth summary, changed-line statistics, error details, limitations and timings. |
| `app_settings` | Non-secret persisted setting overrides: PK `setting_key`, `setting_value`, `updated_at`. Secret-like keys (for example `github_token`, anything containing token/secret/password) are rejected before storage. |

Review-type metadata uses existing columns — no Phase 8 schema change (`schema_migrations` stays `[(1, "initial_schema")]`, `SCHEMA_VERSION == 1`): repository reviews use `repository_source = "local"` or `"github"` (or another Git source), pasted-code reviews use `"pasted-code"`, and GitHub PR reviews use `"github-pr"`. `PersistedReview`/`ReviewListItem` expose derived `review_type` and `review_type_label` properties (`repository` → *Repository review*, `pasted_code` → *Pasted code review*, `github_pr` → *GitHub pull request review*). For a GitHub PR review the repository name is `owner/repo`, the location is the PR HTML URL and the target commit SHA is the PR head SHA.
| `schema_migrations` | Applied migration tracking: version (PK), name and `applied_at` UTC timestamp. |

Indexes cover review `started_at DESC`, status and repository; child tables by `(review_id, position)` / `(run_id, position)`; finding severity; and benchmark run `started_at DESC` and status. Check constraints mirror valid statuses, severities, sides, certainties, probability ranges and non-negative counters.

### Migrations, transactions and validation

- `Database.initialize()` runs the ordered `MIGRATIONS` tuple (`version=1`, `initial_schema`) inside a transaction and records each applied migration in `schema_migrations` (idempotent — existing migrations are not re-applied). Missing core tables (for example after a dropped table) are detected and repaired by re-running the schema statements.
- Repositories validate records before writing (required fields, valid enums, ranges, status/complete consistency) and raise `StorageValidationError` / `StorageError` without partial writes.
- Writes run inside transactions; an exception rolls the whole write back. Deleting a review or benchmark run cascades to its child rows in the same transaction.
- Opening a path whose parent cannot be created, a directory used as a database file or a corrupt/unusable SQLite file raises `StorageError`/`DatabaseUnavailableError`; pages catch these and show friendly messages. Closing connections is guaranteed with context managers or `close()`.

### Automatic review persistence and idempotency

- `run_review()` accepts an optional `repository_info: RepositoryInfo | None = None` (used by Phase 8 pasted-code and GitHub PR reviews) and forwards it to `ReviewRepository.save_review()`. It calls `_persist_review_result()` after the review completes and saves `COMPLETE`, `PARTIAL`, `FAILED` and `EMPTY` results with their true status, findings, rejected findings, quality decisions, agent runs, chunks, errors and limitations.
- The idempotency key is derived deterministically from the review's repository/commit/result identity, and the `review_id` is derived from that key. Saving again with the same key updates the existing review and replaces its child rows inside one transaction (no duplicate parent or child rows). Retrying a save or re-running the same review is therefore idempotent.
- Persistence never changes the review outcome. If the database is unavailable, read-only or raises an error, the exception is logged and stored in `FinalReview.persistence_error` (a successful save sets `FinalReview.persistence_id`); the review's own status, completeness and findings are returned untouched. `run_review()` keeps its existing parameters and return type.
- Automatic persistence uses the supplied settings' database path. In test processes, implicit persistence to the production database is skipped unless a test explicitly injects temporary settings/database.

### Automatic benchmark persistence and retrieval

- After the benchmark runner builds a `BenchmarkRun`, it is saved both to the existing atomic JSON result store (`BENCHMARK_RESULTS_DIR`) and, when SQLite is available, to `benchmark_runs`/`benchmark_cases` via `BenchmarkRepository.save()`.
- `save()` upserts by `run_id` and replaces case rows in one transaction, so saving the same run twice produces one row set.
- SQLite persistence errors are recorded on `BenchmarkRun.persistence_error` and logged; the benchmark result and JSON history still work and the UI shows a warning. The Benchmark page exposes persisted history, previous-run comparisons (same dataset and model), case details, metric history and JSON export.

### Backup and recovery

- **Backup:** stop the Streamlit app (or at least avoid reviews/benchmarks during the copy), then copy `data\reviewguard.db` to a safe location. If SQLite journal files (`reviewguard.db-wal`, `reviewguard.db-shm`, `reviewguard.db-journal`) exist next to it, copy them together with the database. `data/*.db*` runtime files are ignored by git.
- **Restore:** stop the app, replace `data\reviewguard.db` (and remove stale journal/WAL files if the backup has none), then restart. Migrations run automatically on open.
- **Corrupt or incompatible file:** move the bad file aside and restart; a fresh empty database is created and migrations are applied. If SQLite cannot open the configured path, pages show a “database unavailable” message while environment configuration remains usable.
- **Reset:** deleting `data\reviewguard.db` (while the app is stopped) clears review/benchmark history and persisted Settings overrides without touching `.env`, logs, benchmark result JSON files or repositories.
- **Schema repair:** opening the database checks migration tracking and recreates missing core tables. Do not edit the SQLite file manually while the app is running.

---

## Reports: JSON, Markdown and offline HTML

`reviewguard/reporting/` builds reports from persisted records (`PersistedReview`, `BenchmarkRun`), plain dictionaries or an existing `ReportDocument`:

- `report_builder.build_review_report()` / `build_benchmark_report()` / `build_report()` produce a Pydantic `ReportDocument` containing metadata, status/complete/label, summary, repository/commits, model/config, findings, rejected findings, quality decisions, agent runs, chunks, benchmark metrics (review TP/FP/FN/TN and case details), false positives/negatives, counts, errors, limitations and (for reviews) understanding/evidence/fixes. Invalid dictionary input raises Pydantic `ValidationError`; an unrecognised subject type raises `TypeError`.
- **JSON** (`render_json`, `report_to_dict`, `parse_json_report`): deterministic, pretty-printed, sorted-key UTF-8 JSON with a `schema_version`; JSON reports can be parsed back and validated as `ReportDocument`.
- **Review type:** review reports include `metadata["review_type"]` / `metadata["review_type_label"]` and a **Review type** row in Markdown/HTML, so reports clearly distinguish **Repository review** (source `local`, `github`, …), **Pasted code review** (source `pasted-code`) and **GitHub pull request review** (source `github-pr`, repository location = PR URL). Existing headings and rows are preserved.
- **Markdown** (`render_markdown`): readable report with title, status row, executive summary, repository and commits, severity-grouped findings with code evidence and recommended fixes, rejected findings, quality decisions, agent/chunk status, benchmark metrics, FP/FN, errors and limitations. Untrusted text is escaped and code evidence is placed in a dynamically sized backtick fence so embedded backticks or `<script>` text stay literal.
- **HTML** (`render_html`): one self-contained printable document with inline CSS only — **no external JavaScript, CSS, CDN links, iframes or scripts** — so it works fully offline. Every untrusted value (titles, descriptions, evidence, paths, errors, JSON-dumped objects, etc.) is HTML-escaped before insertion; Markdown/HTML renderers never interpret model output as active markup. Print CSS hides controls and keeps sections readable. Badges clearly distinguish `COMPLETE`, `PARTIAL`, `FAILED`, `EMPTY` and `INCOMPLETE` states; incomplete/failed reports carry explicit warning text rather than looking successful.

Reports contain only persisted non-secret data: no GitHub tokens, environment secrets or raw unified diffs are included or exported. Reports also never execute or embed reviewed code as executable content.

---

## Using the Repository page

The page is a short workflow from top to bottom.

### 1. Choose a repository

- **Local Git repository** — enter a folder on your computer, for example `D:\Projects\my-repo` or `examples\demo_repo` relative to the project folder. The folder must contain a Git repository; pointing at a sub-folder inside a repository also works and is resolved to the repository root. Click **Load repository**.
- **GitHub repository** — enter a URL such as `https://github.com/owner/repo` (shorthand `owner/repo`, a `.git` suffix, and links to branches/folders are accepted too). Click **Load repository**. Public repositories work without a token; private repositories need a `GITHUB_TOKEN` with access in `.env` (see [Private repositories and GitHub authentication](#private-repositories-and-github-authentication)).

This reads repository information, branches and the 20 most recent commits. Nothing is modified and **no code from the repository is executed**.

### 2. Repository overview

- **Repository information** — name, source, default branch, location, description, stars (GitHub) and a link to open the repository on GitHub.
- **Branches** — all branches with a short commit SHA; the currently checked-out branch (local) or the default branch (GitHub) is shown first and marked as default.
- **Recent commits** — a table with short SHA, title, author and date. Use the *Show commits from branch* dropdown to load the commits of another branch.

### 3. Select two commits to compare

- **Base commit (old)** and **Target commit (new)** dropdowns list the recent commits (newest first). The default selection compares the second-newest commit with the newest one.
- **⇄ Swap** exchanges the base and target selection.
- **Advanced** expander lets you type any commit reference manually (full/short SHA, branch name, tag, `HEAD~1`, …) for either side. A typed reference overrides the dropdown for that side.
- **Compare commits** validates both references and asks the repository backend for the diff between them. Invalid references show a clear error message instead of a crash.

Changes are measured from **base → target**: a `+` line exists only in the target, a `−` line exists only in the base.

> **GitHub limitations:** for GitHub repositories the diff comes from GitHub's compare API (`/compare/{base}...{target}`). GitHub returns at most 300 changed files per comparison and omits the `patch` (line-by-line diff) for binary files, very large files and very large comparisons. Those files still appear in the changed-files table with their status; they just have no diff table. Local Git repositories use `git diff` and are not affected by these limits.

### 4. Comparison result

- **Base / target commit cards** with short SHA, title, author and date.
- **Metrics**: files changed, added lines, deleted lines, changed sections, and renamed files.
- **Changed files table**: status, file (renames shown as `old → new`), added lines, deleted lines, changed sections, and whether line-by-line details are available (`available`, `binary file` or `not available`).
- **Diff viewer**: one expander per file with a GitHub-style table:
  - **Base** column — line number in the old (base) file
  - **Target** column — line number in the new (target) file
  - **+/−** column — green rows are added, red rows are removed, unchanged context lines have both line numbers
  - **Code** column — the exact line content (HTML-escaped, never interpreted)
  - Hunk headers such as `@@ -10,4 +10,4 @@` and renamed-file notes are shown too
  - The **Show** dropdown filters the viewer to added, modified, deleted or renamed files
  - Binary files, mode-only changes and GitHub patches that are omitted because they are too large are explained instead of showing a table
- **Download raw unified diff** saves the complete diff as a `.diff` file (a manual download; raw diffs are never stored in SQLite or reports).

If the two selected commits are identical (or contain no changes) the page reports *"No differences found"*.

### 5. AI review

After a comparison has been made, the **AI Review (Phase 3)** panel appears below the comparison result.

1. Check the **Ollama model for this review** field (it starts with the effective `OLLAMA_MODEL`, including any Settings override) and change it if you want to try another installed model, for example `llama3.2:1b`.
2. Click **Run AI review**. The review uses the local Ollama server only — no code or prompt ever leaves your computer.
3. Wait for the five agents to finish. Local models can take from seconds to a few minutes per review; the spinner shows which model is running. Each model call may wait up to `OLLAMA_REVIEW_TIMEOUT_SECONDS` (default 180 seconds).
4. The result shows:
   - a green **Review complete** banner, or a red **INCOMPLETE REVIEW** banner listing every agent that failed or was skipped, or an info message for an empty diff,
   - metrics for findings, confirmed findings, potential risks and total duration,
   - the summary, key risks, recommendations and any limitations (including quality rejections and trimmed findings),
   - the status of every agent run with its duration,
   - an **Agent errors** expander when something failed,
   - findings grouped by category (Bugs, Security, Error Handling, Missing Tests, General Suggestions) with severity, confidence, *Confirmed* or *Potential risk*, exact base/target line numbers, the verified code evidence and the recommended fix,
   - the inspected test files and whether test inspection was complete,
   - a **Change understanding** expander with the Change Understanding Agent's summary.
5. The finished review is saved automatically to SQLite; the result object records `persistence_id` on success or `persistence_error` (also logged) on failure without changing the review status. Saved reviews appear on **Dashboard**, **Review History** and **Reports**.

**How the review works**

- **Change Understanding** summarises the purpose and per-file changes and may report clear bugs it notices.
- **Security Review**, **Error Handling Review** and **Test Coverage Review** each look for problems in their category. They all receive the annotated diff (base and target line numbers) and the Change Understanding summary.
- Before the **Test Coverage Review** runs, ReviewGuard reads relevant test files from the target commit (changed test files first, then test files related to changed source files). The Test Coverage Agent must inspect those contents before claiming tests are missing. If inspection is incomplete or unavailable, any Missing Tests findings are downgraded to *Potential risk* and a limitation is shown.
- The **Final Review** agent writes the summary, key risks and recommendations and adjusts severity/confidence for existing findings. It can **never add a finding** or upgrade *Potential risk* to *Confirmed*; the engine enforces this.
- Every model-reported finding is validated against the real diff: the file must be changed in the comparison, the side and line must exist, and the quoted code evidence must match that line. A finding with slightly wrong line information can be relocated when the evidence identifies the line unambiguously; otherwise it is rejected and counted in the *invalid finding(s) rejected* caption.
- Duplicate findings (same file, side and line with the same category or very similar wording, or overlapping findings on same/adjacent lines in the same category with similar wording/description or identical evidence) are removed, keeping the most severe then most confident one. IDs such as `F-01`, `F-02` are assigned in priority order: severity, confidence, category, file, line, title.
- **Review quality (Phase 5):** after the five agents finish, a deterministic layer checks every finding again against the real diff and available code evidence (path, side, line, changed-vs-context line and evidence text). Findings on unchanged context lines are downgraded (`potential`, confidence capped at 0.40, severity one step lower). Non-Security `confirmed` findings need confidence ≥ 0.50 and `critical` severity needs confirmed certainty with confidence ≥ 0.80; severity is only ever reduced. Non-Security findings below `REVIEW_MIN_CONFIDENCE` (default 0.35) are rejected with a recorded explanation, while Security findings are preserved and never suppressed or downgraded solely for low confidence (unsupported evidence is still rejected). Missing Tests findings are never confirmed while test inspection is incomplete and their confidence is capped at 0.50. After deduplication/overlap removal across chunks, at most `REVIEW_MAX_FINDINGS` (default 50) findings are kept by severity then confidence; excess findings are trimmed and counted. Every accepted, adjusted, preserved, rejected, duplicate or trimmed finding records a `QualityDecision` with its original/adjusted values, stage, action, chunk index and explanation, and quality rejections/trimming are also reported in the review limitations.
- If the two commits have no changes, the review finishes immediately with a "nothing to review" message and makes **no** model calls; the result is still persisted with status `EMPTY`.
- If Ollama cannot be reached or a model call raises a connection/HTTP error, the review stops calling the model, marks remaining agents as skipped, keeps any findings already validated and reports the review as **incomplete** (`PARTIAL` or `FAILED`, depending on whether any useful output exists). Malformed JSON is retried once with a repair instruction; if it is still invalid, only that agent fails and the review is reported as **incomplete**.
- The result is kept in the page session for the exact comparison that produced it. Comparing different commits (or loading another branch or repository) hides the old result, so a result is never shown for the wrong pair of commits.
- **Large diffs (Phase 4):** a diff larger than `REVIEW_CHUNK_MAX_CHARS` (default 12,000 annotated characters) is split into chunks, each reviewed independently by the same five agents. Adjacent chunks of the same hunk can overlap (`REVIEW_CHUNK_OVERLAP_CHARS`) so problems spanning a boundary stay visible; findings duplicated by the overlap are removed once. A chunk that does not finish all five agents is retried up to `REVIEW_CHUNK_MAX_RETRIES` times, and other chunks still run when one fails. Every chunk reports its status (`completed`, `partial`, `failed` or `skipped`), attempts, errors and retry errors. Chunks beyond `REVIEW_MAX_CHUNKS` are explicitly marked `skipped` (their changes are not reviewed and the result is not complete). The result summary aggregates chunk summaries and only reads **Review complete** when every chunk and agent completed.

**Review limitations**

- Default reviews no longer silently truncate large diffs: they are chunked. A single diff line larger than the chunk budget is shown in full and flagged as exceeding the budget instead of being cut. The legacy explicit `max_diff_chars` call still truncates the single context and reports a truncation limitation.
- At most 8 test files (up to 6,000 characters each) are inspected; hitting the cap, truncating a file or failing to read one marks test inspection as incomplete.
- For large GitHub repositories, listing files uses the Git Trees API and raises an error if GitHub returns a truncated tree; that becomes an inspection limitation rather than a crash.
- Reviews only see the diff context shown in the annotated diff and the inspected test files. Findings marked *Potential risk* need human judgement.
- The quality layer only reduces confidence, certainty or severity; it never upgrades a finding or proves a real bug exists. Overlap detection is limited to the same/adjacent lines in the same file, side and category, and the `REVIEW_MAX_FINDINGS` cap can trim lower-priority findings.
- Small local models can be slow or produce invalid JSON more often; a failed agent never gets hidden — the review is explicitly marked incomplete.
- A **complete** review means all five agents returned structurally valid, diff-checked answers; it does **not** guarantee that every real problem was found. Small models can miss issues, write a thin summary, or report findings whose quoted code does not match the diff (those are rejected and counted, so a complete review can legitimately show zero findings).

### Line numbers are never invented

Every line number comes directly from the diff's hunk headers (`@@ -old,count +new,count @@`):

- an **added** line has only a target line number,
- a **removed** line has only a base line number,
- a **context** line has both,
- files without hunks (binary, pure rename, mode-only, truncated patch) show no line numbers at all.

Tests check this against the real file contents of temporary Git repositories (`tests/test_git_manager.py`) and against known fixtures (`tests/test_diff_analyzer.py`, `tests/test_github_client.py`, `tests/test_repository_ui.py`).

---

## Using the Benchmark page

The **🧪 Benchmark** page measures how well the existing five-agent review finds known synthetic historical bugs. Full dataset, matching and metric details are in [benchmarks/README.md](benchmarks/README.md).

### What is in the default dataset

`benchmarks/datasets/local_bug_benchmark.json` (`local-history-benchmark`, schema v1) defines three enabled cases, each with a separate `review_input` and `ground_truth`:

| Case | Synthetic bug | Expected file / line | Expected category | Severity |
| --- | --- | --- | --- | --- |
| `division-by-zero` | `divide(a, b)` divides by `b` without checking for zero | `calculator.py:2` | Error Handling | high |
| `unsafe-shell-command` | `run_shell()` concatenates input into `os.system()` | `shell_runner.py:5` | Security | critical |
| `off-by-one-indexing` | `page_items()` returns an extra item (`end + 1`) | `pagination.py:3` | Bugs | medium |

The synthetic Git repository lives in `benchmarks\repositories\local_history_benchmark`. It is generated from fixed files, fixed author/committer identity and fixed UTC timestamps, and can be rebuilt identically and verified against the dataset with:

```powershell
.\.venv\Scripts\python.exe benchmarks\build_local_benchmark_repo.py --force
```

### Workflow

1. Enter or confirm the dataset JSON path in **Benchmark dataset JSON** (default `benchmarks\datasets\local_bug_benchmark.json` from `BENCHMARK_DATASET_PATH`). The **Dataset overview** shows the dataset ID/name, case counts, canonical SHA-256 fingerprint, case table (file, lines, category, severity, evaluated commit) and the warning that ground truth is never sent to review.
2. In **Cases to run**, keep all enabled cases, pick several, or pick one. Disabled cases, if selected, are labelled and reported as **skipped**; they never enter the review phase.
3. Enter an installed Ollama model (it starts with the effective `OLLAMA_MODEL`, for example `llama3.2:1b`) and click **Run selected benchmark cases**. Cases run sequentially through the real five-agent `run_review()` pipeline; each case uses five model calls (plus retries for invalid JSON), so local models can take several minutes per case.
4. The **Selected benchmark run** section shows:
   - a green **Benchmark run complete** banner only when every case completed, otherwise a red **INCOMPLETE/FAILED BENCHMARK RUN** banner listing completed, incomplete, failed and skipped counts,
   - run metadata, dataset fingerprint/path, model, timestamps, duration and saved JSON path,
   - **TP / FP / FN / TN** cards and **Precision / Recall / F1 / FPR** cards,
   - a self-contained HTML bar chart for the four 0–1 metrics,
   - expanders for metric formulas, zero-denominator rules, TN/FPR proxy limitations and reproducibility metadata,
   - a **Case results** table and one expander per case with status, ground truth, matching/false-positive/false-negative explanations, accepted findings, rejected findings and limitations,
   - **False-positive and false-negative summary** tables explaining every unmatched prediction and ground truth.
5. Click **Download benchmark run (JSON)** to save the canonical run result. **Benchmark history** lists every saved JSON run newest-first; select any run to inspect it again. Incomplete/failed runs remain explicitly incomplete in history.
6. Below the Phase 6 sections, **Persisted benchmark history (SQLite)** shows runs saved automatically to SQLite with metric history, previous-run comparison for the same dataset/model, per-case details and a gated JSON download for the selected persisted run. If SQLite is empty, only an informational message is shown. SQLite persistence failure appears as a warning and never hides or changes the benchmark result.

### Review / ground-truth separation (critical rule)

- The review phase receives only `BenchmarkReviewInput`: **`repository`**, **`base_commit`** and **`target_commit`**. Nothing else from the dataset case or scoring metadata is passed to the agents.
- The fixing commit (`fix_commit`), fixing commit SHA/title, fixing diff, ground-truth findings, line ranges and explanations are used **only after the review finishes** to score the result. They never appear in review prompts, annotated diffs, test-file contents or review context.
- A real-pipeline test runs the five agents with a mocked LLM that records every system prompt and user prompt, and asserts that the fixing SHA/full+short form, fixing commit title, fixing diff code and a ground-truth explanation marker never appear in any prompt. They appear only in the saved result's scoring metadata.
- No code from the benchmark repository is ever executed. Repository access is read-only, exactly like the Repository page.

### Matching, metrics and limitations

- **Matching** is deterministic and greedy one-to-one: each ground truth matches at most one accepted finding and each finding matches at most one ground truth. Rules can be configured per ground truth (`line_tolerance`, `min_text_similarity`, `require_category_match`, extra `category_compatibility`) or inherited from the runner default (`line_tolerance=1`, `min_text_similarity=0.1`, require category match). Text similarity is token-Jaccard between finding title+description and ground-truth explanation. Every matched and unmatched decision records a readable reason.
- **Duplicate predictions** on the same normalized file/line/side/category as an earlier finding are labelled; only extra copies are counted in `duplicate_predictions`, while each unmatched prediction still counts once as FP.
- **Counts:** `TP` = matched findings, `FP` = unmatched findings, `FN` = unmatched ground truths. `TN` is a **line-level proxy**: eligible changed lines (added target lines and removed base lines) outside ground-truth locations that are not flagged by accepted findings. Only completed cases contribute to aggregate metrics; an incomplete/failed/skipped case is never scored into the aggregate and the run is never marked complete.
- **Formulas:** `precision = TP / (TP + FP)`, `recall = TP / (TP + FN)`, `F1 = 2 * precision * recall / (precision + recall)`, `FPR = FP / (FP + TN)`.
- **Zero denominators** are reported as `0.0` (no positive predictions → precision 0; no ground truth → recall 0; no precision + recall → F1 0; no negative cases → FPR 0).
- **FPR is not a universal code-review false-positive rate.** It is a transparent line-level proxy for these synthetic fixtures; small synthetic data also cannot prove general real-world review quality. See [Current limitations](#current-limitations).

---

## Try it with the demo repository

A small four-commit demo repository lives in `examples\demo_repo`, and `examples\create_demo_repo.py` rebuilds it deterministically (fixed authors and dates).

To rebuild it from scratch:

```powershell
.\.venv\Scripts\python.exe examples\create_demo_repo.py --force
```

Its history is:

1. `Initial commit` — `app.py`, `utils.py`, `old_notes.txt`, `README.md`
2. `Add input validation to greet` — `app.py` and `README.md` modified
3. `Add multiply helper and usage docs` — `utils.py`, `app.py`, `docs/usage.md`
4. `Rename utils.py to math_utils.py, add divide and tests` — `utils.py` renamed to `math_utils.py` with edits, `old_notes.txt` deleted, `app.py` modified, `tests/test_math_utils.py` added

On the Repository page choose **Local Git repository**, enter `examples\demo_repo`, click **Load repository**, then **Compare commits** with the default selection (commit 3 → commit 4). You should see **4 changed files**, **+23 / −8 lines**, **5 changed sections**, with an added, a modified, a deleted and a renamed file.

The **AI Review** panel then appears below the comparison. Keep the default model (or type another installed one) and click **Run AI review**: the Test Coverage Agent will inspect the changed `tests/test_math_utils.py` at the target commit before deciding whether anything is untested. With a local model such as `llama3.2:1b` a review can take several minutes (about four minutes in a real run on the development machine used for this project) and the result depends on the model's answers; every finding shown has been checked against the real diff. Small 1B models sometimes miss issues, return a thin summary, or report findings that fail the diff check and are rejected — a review can therefore finish as complete with zero findings. After it finishes, open **Review History**, **Dashboard** or **Reports** to inspect the persisted record and export it.

To check the GitHub integration, try a small public repository such as `https://github.com/octocat/Hello-World`. Remember that unauthenticated requests share a limit of 60 per hour per IP address (see [Configuration](#configuration)).

---

## Current limitations

**Scope (Phases 1–8 complete at v1.0.0)**

- Pasted-code reviews are validated and reviewed as text against a synthetic added-file diff only. There is no repository context and no test-file inspection for pasted code; uploaded files/binaries and multi-file pastes are not supported (one pasted snippet per review). Input is capped at 100,000 characters, 5,000 lines and a 200-character file name/label.
- GitHub pull request reviews require the PR to be accessible (public, or private with a `GITHUB_TOKEN` having `repo` access and permission to read the PR). Only pull request reviews with event `COMMENT` can be published; approval, request-changes, inline suggestion blocks, resolving threads and editing/deleting existing GitHub comments are not supported. Publication is manual and irreversible from the app (comments are not retracted).
- When a PR contains files without line-level patch details (binary, very large or GitHub-omitted patches), inline comments are disabled and the review is published as a summary-only review body. Unmapped findings always stay in the summary body; the app never guesses line locations.
- Private-repository support uses a static personal access token from `.env`/environment; there is no OAuth/browser sign-in flow, GitHub App, GitHub Enterprise Server or per-user credential store. Tokens are never stored in SQLite, reports or logs, and `.env` is never modified by the app or tests.
- There is no code execution anywhere: repository access is read-only, pasted code is never run/compiled/imported, and review agents only read code as text. PR review previews are generated from the PR diff and test-file inspection only.
- Persistence is a single local SQLite file intended for one user on one machine. There is no multi-user concurrency layer, remote database server, authentication or automatic scheduled backup; copy `data\reviewguard.db` while the app is stopped to back it up (see [Backup and recovery](#backup-and-recovery)).
- The database stores findings and code-evidence snippets from the diff, but never the raw unified diff or full repository source. Reports and exports contain only persisted non-secret data; `GITHUB_TOKEN` is never stored, displayed or exported.
- Settings overrides persist only the eight mutable non-secret review settings. Host, paths, logging, app environment and `GITHUB_TOKEN` remain environment/`.env` settings and require editing `.env`/environment plus an app restart.
- The Phase 6 benchmark has three small synthetic historical bug cases with deterministic diffs. It is a regression/benchmarking aid, not a comprehensive benchmark. Matching is lexical/proximity-based (token Jaccard + line tolerance + optional category compatibility), so a real finding worded very differently from the ground-truth explanation can be missed; rules are configurable per ground truth.
- Benchmark FPR uses the documented line-level TN proxy, not a universal code-review false-positive rate. Only completed cases contribute to aggregate metrics. Results depend on the local model; incomplete/failed/skipped cases are excluded and any non-complete run is clearly marked as such.
- Automated benchmark, review, reporting and UI tests mock the LLM / use a scripted structured LLM and temporary databases; no live Ollama benchmark or review was run as part of the automated test suite.
- The Phase 5 quality layer is deterministic and conservative: it validates evidence, calibrates certainty/confidence/severity, removes duplicates/overlaps across chunks and caps the finding count, but it does not add findings, run tests or verify that a real bug exists. Findings are AI suggestions and still need human judgement.
- Overlap detection only compares findings in the same file, side and category on the same or adjacent lines; findings with different wording farther apart are not merged. The maximum finding count keeps the highest severity then confidence findings, so lower-priority real issues can be trimmed when the cap is reached.
- Reports are generated from persisted records only; unsaved reviews or raw benchmark JSON files not present in SQLite are not reportable from the Reports page. Review History shows up to the newest 200 matches in reports selectors, while its table paginates all persisted reviews.
- Findings are AI suggestions. A finding marked *Confirmed* means the model was confident and the evidence was consistent with the real changed diff — not that a human verified it; *Potential risk* findings explicitly need human judgement. The quality layer can only reduce certainty or severity, never increase them.

**GitHub API**

- Without a `GITHUB_TOKEN`, only public GitHub repositories are accessible through the free REST API and the limit is 60 requests per hour per IP address; with a token the limit is 5,000 per hour. Shared IP addresses can exhaust the unauthenticated limit; the app reports the reset time. If the limit is exhausted, GitHub features fail with a clear error while local Git repositories and pasted-code reviews keep working.
- Private repositories and private pull requests require a `GITHUB_TOKEN` with `repo` scope (classic) or equivalent fine-grained read permissions (plus pull-request write permission to publish reviews) and an account that can access the repository. Missing/invalid/expired tokens, missing permissions, unavailable repositories and rate limits produce clear typed errors with any token redacted; the app does not offer a browser sign-in flow.
- GitHub's compare API returns at most 300 changed files per comparison and omits the line-by-line `patch` for binary files, very large files and very large comparisons. The pull-request files API is fetched with pagination; files without a `patch` are still listed and reviewed as changed-file headers, have no invented line numbers and cause PR inline comments to fall back to a safe summary-only preview. Those files still appear in the changed-files table with their status but have no diff table; the review records a limitation for files without line details.
- A PR review cannot be published without a valid `GITHUB_TOKEN` able to write pull-request reviews on that repository; public read access alone is not enough to post. GitHub's API may reject a review if the PR changed after it was loaded; reload the PR and review again.
- Test-file inspection makes one Git Trees request plus one Contents request per inspected test file. If GitHub truncates a very large tree, or the Contents API does not return a file (for example a file larger than 1 MB), test inspection is marked incomplete and Missing Tests findings are downgraded to *Potential risk*.
- Internet access is required for GitHub repositories; local Git repositories work offline.

**Ollama and model availability**

- Reviews need a local Ollama server and a model that is actually installed. The default configured model is `llama3.2:1b`. If it is not installed, the Home page status shows *Not ready*, and a review using a missing model fails with an Ollama HTTP 404 / model-not-found error and is reported as **INCOMPLETE REVIEW**. Run `ollama list` and either pull the model or enter an installed model in the **Ollama model for this review** field / change `OLLAMA_MODEL` in `.env` / change it on the Settings page.
- Model names with a tag must match exactly (`llama3.2:1b` is not `llama3.2:3b`). A name without a tag matches any installed tag of that model family.
- Local models use RAM and CPU/GPU. 1B–3B models are the safest choice on a low-memory machine; larger models may not fit. A review makes five model calls, once per agent (a call may be repeated once if the answer is not valid JSON), so a 1B model typically takes a few minutes. Each request is limited by `OLLAMA_REVIEW_TIMEOUT_SECONDS` (default 180 s).
- Small models can return text that is not valid JSON, miss issues, or quote code inaccurately. Malformed answers are retried once; if still invalid, that agent fails and the review is marked incomplete. Findings whose quoted code does not match the diff are rejected and counted.
- Only the installed models can be used; the app does not download models itself and does not call any paid or cloud AI service.

**Review completeness**

- For a comparison with changes, a review is marked **complete** only when every chunk and all five agents completed without failing or being skipped. If any agent or chunk fails/is skipped, or chunks are skipped because `REVIEW_MAX_CHUNKS` was reached, the result shows a red **INCOMPLETE REVIEW** banner and lists the missing agents/chunks; findings that were already validated are still shown. Persisted status distinguishes `PARTIAL` (some useful output) from `FAILED` (no useful output) and `EMPTY` (no changes).
- "Complete" means every chunk's five agents returned structurally valid, diff-checked answers — not that every real issue was found. Model quality varies, especially with small models.
- When the two commits have no changes, the review returns a "nothing to review" result with no model calls (shown as an info message rather than a completion banner) and persists status `EMPTY`.
- Chunking uses character budgets, not token counting, and never drops diff lines; a single oversized diff line becomes its own over-budget chunk shown in full. Overlap repeats boundary lines by design and duplicates are removed globally. Every chunk costs five model calls (plus retries), so very large diffs can be slow with local models; `REVIEW_MAX_CHUNKS` bounds the maximum chunks reviewed and anything beyond it is reported as skipped/incomplete.
- At most 8 test files (up to 6,000 characters each) are inspected. Hitting the cap, truncating a file, failing to read one, or having no repository file reader marks test inspection as incomplete; any Missing Tests findings are then downgraded to *Potential risk*.
- The agents see only the annotated diff and the inspected test files, not the whole repository. Reviews do not execute code, run tests, or modify the repository.

**Persistence and report limitations**

- SQLite persistence and report generation are local and synchronous; very large histories can slow page queries, and the Dashboard/History/Benchmark pages only show the newest limited windows (for example the newest 20 recent reviews on the Dashboard and newest 50 persisted benchmark runs on the Benchmark page).
- HTML reports are self-contained and printable but intentionally simple: no interactive filtering, collapsible sections or charts requiring JavaScript.
- Markdown/HTML previews are rendered from the same text offered for download; untrusted content is escaped, so raw HTML inside reviewed code/evidence appears as literal text rather than active markup.
- Automated tests verify persistence/report behavior with mocked reviews and benchmarks; they do not prove real-model answer quality.

---

## Configuration

Settings are read from **environment variables**. On startup, `reviewguard/config.py` loads the `.env` file in the project root using `python-dotenv` (`load_dotenv(..., override=False)`). Real environment variables take priority over values in `.env`. After changing `.env`, **restart the app**. The eight mutable review settings can also be overridden from the **Settings** page and persisted in SQLite; valid persisted overrides are applied on top of environment/`.env` values by `load_effective_settings()`/`apply_setting_overrides()`.

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Address of the Ollama server. `localhost:11434` is also accepted and gets `http://` added automatically. |
| `OLLAMA_MODEL` | `llama3.2:1b` | Model to use for reviews. Must be installed in Ollama. Mutable via Settings. |
| `OLLAMA_TIMEOUT_SECONDS` | `10` | Seconds to wait for Ollama before reporting it as unreachable (status check). Must be greater than 0. |
| `OLLAMA_REVIEW_TIMEOUT_SECONDS` | `180` | Seconds one Ollama generation request during a review may wait (each agent call, including a repair retry call, gets this long). Local models are slower than status checks. Must be a finite number greater than 0. Mutable via Settings and overridable per review in the AI Review panel. |
| `REVIEW_CHUNK_MAX_CHARS` | `12000` | Maximum annotated-diff characters per chunk sent to the model. Diffs larger than this are chunked instead of truncated. Must be a whole number greater than 0. Mutable via Settings (`review_chunk_chars`). |
| `REVIEW_CHUNK_OVERLAP_CHARS` | `1000` | Overlap between adjacent chunks of the same hunk so issues across a boundary remain visible. `0` disables overlap. Must be a whole number ≥ 0. Mutable via Settings. |
| `REVIEW_CHUNK_MAX_RETRIES` | `0` | Extra attempts for a chunk whose five agents did not all finish. `0` means one attempt; `1` retries once. Must be a whole number ≥ 0. Mutable via Settings. |
| `REVIEW_MAX_CHUNKS` | `30` | Maximum number of chunks one review may run. Chunks beyond this limit are explicitly marked `skipped`; the review is never complete in that case. Must be a whole number greater than 0. Mutable via Settings. |
| `REVIEW_MIN_CONFIDENCE` | `0.35` | Minimum confidence for non-Security findings. Findings below it are rejected with an explanation; Security findings are preserved and never suppressed or downgraded solely for low confidence. Must be a finite number from 0 to 1 (inclusive). Mutable via Settings. |
| `REVIEW_MAX_FINDINGS` | `50` | Maximum accepted findings kept in one review. Findings are kept by severity then confidence; the excess is trimmed and recorded in quality decisions and limitations. Must be a whole number greater than 0. Mutable via Settings. |
| `BENCHMARK_DATASET_PATH` | `benchmarks/datasets/local_bug_benchmark.json` | Benchmark dataset JSON path. Relative paths are resolved from `D:\ReviewGuardAI`; the repository path inside the dataset is relative to the dataset's own folder. |
| `BENCHMARK_RESULTS_DIR` | `benchmarks/results` | Folder where benchmark run JSON files are saved for history and download. Relative paths are resolved from `D:\ReviewGuardAI`. |
| `REVIEWGUARD_DB_PATH` | `data/reviewguard.db` | Phase 7 SQLite database path. Relative paths are resolved from `D:\ReviewGuardAI`. `DATABASE_PATH` is accepted as an alias. Its parent folder is created automatically. |
| `GITHUB_TOKEN` | *(empty)* | **Optional.** A GitHub personal access token. Public repositories work **without** it and anonymous access is limited to 60 requests/hour; a token raises the limit to 5,000/hour, enables access to private repositories/pull requests the account can read (use `repo` scope for classic tokens, or fine-grained contents/pull-request read + pull-request write to publish reviews) and is required to publish PR reviews. Leave empty unless needed and never commit a real token. Never stored in SQLite, displayed in the UI, logged, included in error messages/`repr` or exported. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. |
| `LOG_DIR` | `logs` | Folder for the log file. Relative paths are resolved from `D:\ReviewGuardAI`. |
| `APP_ENV` | `development` | Free-form label for the environment (shown on the landing page). Direct `Settings(app_env="testing")` constructions without a database path use an in-memory database for test isolation. |

Invalid values (for example `LOG_LEVEL=chatty`, `OLLAMA_TIMEOUT_SECONDS=-5`, `REVIEW_MIN_CONFIDENCE=1.5` or `REVIEW_MAX_FINDINGS=0`) do not crash the app: a warning is logged and the default is used. A blank `GITHUB_TOKEN` is treated as not set. Invalid persisted setting overrides are logged and ignored rather than breaking startup.

**How model matching works:** if `OLLAMA_MODEL` includes a tag (`llama3.2:1b`), that exact model must be installed. If it has no tag (`llama3.2`), any installed tag of that model family (`llama3.2:1b`, `llama3.2:latest`, …) counts as available.

**GitHub API limits and errors:** the GitHub client uses only GitHub's free REST API at `https://api.github.com` (`GET /repos/{owner}/{repo}`, `/branches`, `/commits`, `/commits/{ref}`, `/compare/{base}...{target}`, pull-request endpoints `GET /pulls/{number}`, `GET /pulls/{number}/files?per_page=100` (paginated), and the single confirmation-gated write `POST /pulls/{number}/reviews`). For the AI review's test-file inspection it also uses the Git Trees API (`GET /git/trees/{sha}?recursive=1`) and the Contents API (`GET /contents/{path}?ref={sha}`). Without a token GitHub allows 60 requests per hour per IP address; with `GITHUB_TOKEN` the limit is 5,000 per hour and private repositories/pull requests the token can access become available. Loading a repository and comparing two commits takes about half a dozen requests, inspecting test files adds one tree request plus one request per inspected test file (at most 8), and loading a pull request takes two requests (metadata + paginated files). When a limit is reached (HTTP 429, or HTTP 403 with `X-RateLimit-Remaining: 0` / `Retry-After`) the client raises a typed rate-limit error that says when the limit resets and how to raise it with `GITHUB_TOKEN`. Network failures, timeouts, 401/403 permission problems, 404s (missing or inaccessible private repositories/PRs) and other API errors are turned into readable messages with the token redacted (`[REDACTED]`) and never include credentials.

**Local Git safety:** the backend only runs read-only Git commands (`rev-parse`, `symbolic-ref`, `for-each-ref`, `log`, `diff`, `ls-tree` and `show` for reading repository files during test inspection). The diff command uses `--no-ext-diff --no-textconv` so that helper programs configured inside a repository cannot run, `GIT_TERMINAL_PROMPT=0` prevents credential prompts, and commit references that start with `-` or contain whitespace are rejected. File reading validates that paths are repository-relative (rejecting absolute paths, drive paths and `..`), reads from the requested commit rather than the working tree, caps a single local file read at 500,000 characters (test inspection truncates each test file to 6,000 characters before showing it to the model), and never executes repository code. The AI review reads code only as text. Reports and the UI never execute reviewed code either.

---

## Project structure

```text
D:\ReviewGuardAI\
│
├── app.py                              # Streamlit entry point + sidebar navigation (Home, Dashboard, Repository, AI Review, Pasted Code, GitHub PR, Review History, Benchmark, Reports, Settings)
├── requirements.txt                    # Third-party packages (Phase 3 adds langgraph + pydantic; Phases 7–8 use stdlib sqlite3 and existing requests)
├── .env.example                        # Template for configuration values (Ollama, chunking, Phase 5 quality, Phase 6 benchmark, Phase 7 database path, optional GITHUB_TOKEN with private-repo/PR scope notes)
├── .env                                # Your local configuration (not committed; never read/printed by tests)
├── .gitignore                          # Keeps venv, .env, logs, benchmark JSON results and runtime SQLite database files out of git
├── README.md                           # This file
│
├── .streamlit\
│   └── config.toml                     # Streamlit theme, port 8501, localhost-only binding
│
├── .venv\                              # Python virtual environment (on D:)
│
├── data\                               # Runtime SQLite database folder (created automatically)
│   └── reviewguard.db                  # Default database (created at runtime; ignored by git)
│
├── examples\
│   ├── create_demo_repo.py             # Rebuilds the demo repository deterministically
│   └── demo_repo\                      # Small 4-commit Git repository for trying the Repository page
│
├── benchmarks\                         # Phase 6 historical bug benchmarking
│   ├── README.md                       # Dataset, matching, metrics, leakage separation and rebuild documentation
│   ├── build_local_benchmark_repo.py   # Rebuilds + verifies the deterministic synthetic benchmark Git repo
│   ├── datasets\
│   │   └── local_bug_benchmark.json    # Three-case dataset (review_input separate from ground_truth)
│   ├── repositories\
│   │   └── local_history_benchmark\    # Generated deterministic synthetic Git repository (never executed)
│   └── results\                        # Created at runtime: saved benchmark run JSON history
│
├── reviewguard\                        # Main application package
│   ├── __init__.py                     # App name and version (1.0.0)
│   ├── config.py                       # Loads + validates settings from .env/environment, mutable override specs, test/production DB safety guards
│   ├── logging_config.py               # Console + rotating file logging
│   ├── ollama_client.py                # Ollama connection/status checks + generate() for reviews
│   ├── pasted_review.py                # Phase 8: pasted-code validation -> synthetic comparison -> run_review(), labelled pasted-code
│   ├── pr_review.py                    # Phase 8: PR review via run_review(), local preview/inline mapping/safe fallback, confirmation-gated publish helper
│   │
│   ├── ui\
│   │   ├── __init__.py
│   │   ├── common.py                   # Shared page helpers: open_database(), effective settings with persisted overrides, override key list
│   │   ├── landing.py                  # Home page: hero, system status, safe configuration, roadmap (Phases 1–8 complete, v1.0.0)
│   │   ├── dashboard.py                # Dashboard page: live SQLite totals, empty state, DB-unavailable handling
│   │   ├── repository.py               # Repository page: source form, overview, commit picker, diff viewer
│   │   ├── review.py                   # AI Review panel: model input, run button, result rendering (shared by Repository + AI Review + new pages)
│   │   ├── pasted_code.py              # Phase 8 Pasted Code page: language/file/model inputs, validation errors, labelled result
│   │   ├── github_pr.py                # Phase 8 GitHub PR page: load PR, run local review, preview, explicit confirmation checkbox + publish
│   │   ├── history.py                  # Review History page: search/filter/sort/paginate, detail view, review-type labels, report downloads
│   │   ├── benchmark.py                # Benchmark page: Phase 6 workflow + persisted SQLite history/comparisons/export
│   │   ├── reports.py                  # Reports page: select persisted review/benchmark, preview and download JSON/Markdown/HTML
│   │   └── settings.py                 # Settings page: safe read-only config + validated mutable overrides persisted in SQLite
│   │
│   ├── integrations\
│   │   ├── __init__.py
│   │   ├── repository.py               # Shared data models, exceptions, RepositorySource interface, compare_commits()
│   │   ├── git_manager.py              # LocalGitRepository: read-only git CLI access (+ list_files/read_file)
│   │   └── github_client.py            # GitHubClient: GitHub REST API (public/private, PR models & GET methods, token redaction, confirmation-gated review POST)
│   │
│   ├── analysis\
│   │   ├── __init__.py
│   │   ├── diff_analyzer.py            # Unified diff parser: files, hunks, changed sections, line numbers
│   │   ├── chunking.py                 # Phase 4: split parsed diffs into overlapping chunks, preserve line refs
│   │   └── code_loader.py              # Phase 8: pasted-code validation/limits/languages/path safety -> synthetic added-file diff
│   │
│   ├── agents\                         # Phase 3 multi-agent review engine (+ Phase 4 chunking, Phase 5 quality, Phase 7 persistence hook)
│   │   ├── __init__.py                 # Public exports
│   │   ├── schemas.py                  # Pydantic draft/final models, enums, QualityDecision, ChunkRun/ReviewStatus, persistence fields
│   │   ├── context.py                  # ReviewContext: annotated diff, file index, test inspection, chunk contexts
│   │   ├── validation.py               # Checks findings against the real diff (path/side/line/evidence)
│   │   ├── dedup.py                    # Duplicate/overlap detection, priority sorting, category counts
│   │   ├── quality.py                  # Phase 5 deterministic evidence/confidence/severity rules, decisions, finding cap
│   │   ├── llm.py                      # StructuredLLM: JSON parsing, repair retry, LLM errors
│   │   ├── prompts.py                  # Structured prompts shared by all five agents
│   │   ├── base.py                     # AgentRequest/AgentFindings, BaseReviewAgent, LLMFindingAgent
│   │   ├── test_inspector.py           # Finds and reads relevant test files at the target commit
│   │   ├── change_understanding.py     # Agent 1: Change Understanding
│   │   ├── security_agent.py           # Agent 2: Security Review
│   │   ├── error_handling_agent.py     # Agent 3: Error Handling Review
│   │   ├── test_coverage_agent.py      # Agent 4: Test Coverage Review
│   │   ├── final_review_agent.py       # Agent 5: Final Review
│   │   └── graph.py                    # LangGraph pipeline, chunking/retries, aggregate review, run_review() + automatic SQLite persistence
│   │
│   ├── benchmarking\                   # Phase 6 historical bug benchmark (separate review and scoring phases)
│   │   ├── __init__.py                 # Public exports
│   │   ├── models.py                   # Pydantic dataset/case/review-input/ground-truth/matching/metrics/run models
│   │   ├── dataset_loader.py           # Dataset JSON validation, SHA-256 fingerprint, relative repo resolution
│   │   ├── repository_builder.py       # Deterministic synthetic Git history builder (fixed identity/dates)
│   │   ├── matcher.py                  # Explainable one-to-one greedy matching, category/tolerance rules, duplicates
│   │   ├── metrics.py                  # TP/FP/FN/TN, precision/recall/F1/proxy FPR, zero-denominator rules
│   │   ├── result_store.py             # Atomic JSON persistence, history listing, canonical export, safe run IDs
│   │   ├── report.py                   # Human-readable run summary lines (complete/incomplete warnings)
│   │   └── runner.py                   # Single/selected/all-case runner, failure isolation, statuses, reproducibility + SQLite persistence hook
│   │
│   ├── storage\                        # Phase 7 SQLite persistence (standard library sqlite3)
│   │   ├── __init__.py                 # Public storage API
│   │   ├── database.py                 # Database path handling, connections, PRAGMAs, transactions, StorageError types
│   │   ├── schema.py                   # 10-table normalised schema, constraints and indexes (SCHEMA_VERSION = 1)
│   │   ├── migrations.py               # Versioned migrations, schema_migrations tracking, missing-table repair
│   │   ├── models.py                   # PersistedReview, DashboardStats, ReviewListItem, review-type helpers (repository/pasted_code/github_pr), SEVERITY_ORDER, UTC helper
│   │   └── repositories.py             # ReviewRepository, BenchmarkRepository, SettingsRepository, dashboard stats, idempotency keys (no Phase 8 schema change)
│   │
│   └── reporting\                      # Phase 7 shared report building and renderers
│       ├── __init__.py                 # Public API: build_report, render_json/markdown/html, report_formats, parse_json_report
│       ├── report_builder.py           # ReportDocument Pydantic model + review/benchmark builders from persisted records
│       ├── json_report.py              # Deterministic JSON rendering, parsing/validation, dict conversion
│       ├── markdown_report.py          # Readable Markdown rendering (status, findings grouped by severity, evidence, fixes, metrics, limitations)
│       └── html_report.py              # Self-contained printable offline HTML with escaping and status badges (no scripts/external assets)
│
├── tests\                              # Unit/integration/UI tests (standard library unittest)
│   ├── __init__.py
│   ├── agent_test_helpers.py           # Shared fake comparison, predetermined findings, scripted LLM
│   ├── phase7_ui_helpers.py            # Temporary-DB/seed helpers for Phase 7 UI tests
│   ├── test_config.py                  # Configuration loading (incl. Phase 4–6 settings and invalid-value fallbacks)
│   ├── test_ollama_client.py           # Ollama client (mocked HTTP, no server needed)
│   ├── test_diff_analyzer.py           # Diff parsing: all change types, line numbers, edge cases
│   ├── test_git_manager.py             # Real temporary Git repos: validation, branches, commits, comparisons, file reading
│   ├── test_github_client.py           # GitHub client with a fake HTTP session: payloads, errors, rate limits, file reading
│   ├── test_agent_schemas.py           # Pydantic validation of model drafts and final review models
│   ├── test_agent_llm.py               # JSON parsing, repair retry, invalid model responses, Ollama generate()
│   ├── test_agent_context.py           # Context/annotated diff, finding validation, dedup, test inspector
│   ├── test_agent_prompts.py           # Structured prompts and renderers
│   ├── test_agents.py                  # Each of the five agents tested independently (mocked LLM)
│   ├── test_agent_pipeline.py          # LangGraph order, full mocked review, failures, empty diff, Ollama errors
│   ├── test_chunking.py                # Phase 4 chunk planner/context unit tests (budgets, overlap, line numbers)
│   ├── test_chunked_review.py          # Phase 4 chunked reviews, retries, prompts, statuses and cross-chunk dedup
│   ├── test_review_quality.py          # Phase 5 deterministic quality rules, decisions, caps and compatibility paths
│   ├── test_benchmarking.py            # Phase 6 models, dataset/rebuild, leakage proof, matching, metrics, runner/store
│   ├── test_storage.py                 # Phase 7 schema/migrations/transactions/CRUD/cascades/idempotency/validation/settings/dashboard/persistence hooks
│   ├── test_reporting.py               # Phase 7 report builders, JSON round-trip, Markdown/HTML content, XSS escaping, offline HTML, statuses
│   ├── test_phase7_integration.py      # Phase 7 mocked review/benchmark -> SQLite -> reports/exports integration
│   ├── test_pasted_code.py             # Phase 8 pasted-code validation, limits, languages, path safety, synthetic diff/line numbers
│   ├── test_pasted_review.py           # Phase 8 mocked pasted-code pipeline, findings, persistence/idempotency, failure isolation, report label
│   ├── test_pr_review.py               # Phase 8 GitHub PR retrieval/auth errors/token redaction, preview mapping/fallback, confirmation gate, persistence/reporting
│   ├── test_phase8_integration.py      # Phase 8 mocked repository + pasted-code + GitHub PR reviews -> temp SQLite -> review-type-aware reports/exports
│   ├── test_repository_ui.py           # Repository page workflow via Streamlit AppTest (no browser needed)
│   ├── test_review_ui.py               # AI Review panel + full mocked pipeline through the Repository page
│   ├── test_pasted_code_ui.py          # Phase 8 Pasted Code page via AppTest (validation errors, mocked result, persistence warning)
│   ├── test_github_pr_ui.py            # Phase 8 GitHub PR page via AppTest (errors, preview, confirmation checkbox gate, publish, fallback, no token leaks)
│   ├── test_benchmark_ui.py            # Phase 6 Benchmark page via AppTest (overview, scripted run, incomplete history, export)
│   ├── test_dashboard_ui.py            # Dashboard page via AppTest (totals, empty state, DB errors, recent data)
│   ├── test_history_ui.py              # Review History page via AppTest (search/filter/sort/paginate, detail, downloads)
│   ├── test_reports_ui.py              # Reports page via AppTest (review/benchmark selection, previews, downloads, statuses)
│   ├── test_settings_ui.py             # Settings page via AppTest (safe read-only rows, validation, save/apply/reset, DB errors)
│   ├── test_benchmark_persisted_ui.py  # Benchmark persisted SQLite history/comparisons/case details/export via AppTest
│   └── test_app_navigation_ui.py       # Sidebar navigation registration (incl. Pasted Code + GitHub PR) and default page via AppTest
│
└── logs\                               # Created automatically at runtime
    └── reviewguard.log                 # Current log file (rotated at ~1 MB)
```

---

## How it works

### App entry point and navigation (Phase 1, updated for Phase 8)

```text
app.py
  │  1. get_settings()             -> reviewguard/config.py       (reads .env + environment, never prints secrets)
  │  2. setup_logging()            -> reviewguard/logging_config.py (console + logs/reviewguard.log)
  │  3. load_effective_settings()  -> reviewguard/ui/common.py      (applies persisted non-secret SQLite overrides safely)
  │  4. st.set_page_config()       -> page title, icon, wide layout
  │  5. st.navigation(...)         -> sidebar:
  │        Home (default), Dashboard, Repository, AI Review, Pasted Code, GitHub PR,
  │        Review History, Benchmark, Reports, Settings
  ▼
Home: reviewguard/ui/landing.py
  │  check_ollama()                -> reviewguard/ollama_client.py
  │                                    GET {OLLAMA_HOST}/api/version
  │                                    GET {OLLAMA_HOST}/api/tags
  ▼
ConnectionStatus (reachable? model_available? version? installed models? message?)
  └─ shown on the page as a green success, yellow warning or red error card
```

### SQLite storage architecture (Phase 7)

```text
Settings.database_path (default <project>/data/reviewguard.db; tests inject temp paths)
  │
  ▼
storage/database.py  Database(path)
  │  - path validation; parent directory creation for file DBs
  │  - short-lived connections (file DBs) or one shared connection (:memory:)
  │  - PRAGMA foreign_keys = ON, busy_timeout; row_factory = sqlite3.Row
  │  - transaction() context manager -> BEGIN/COMMIT/ROLLBACK; always closes
  │  - StorageError / DatabaseUnavailableError / StorageValidationError
  ▼
storage/migrations.py  initialize()
  │  - creates schema_migrations if missing
  │  - applies pending MIGRATIONS (v1 initial_schema) transactionally
  │  - detects + repairs missing core tables idempotently
  ▼
storage/repositories.py
  ├─ ReviewRepository
  │    save_record(record) / save_final_review(...)  -> stable idempotency_key + review_id
  │       - validates record first
  │       - one transaction: upsert parent review; replace agent_runs/findings/
  │         rejected_findings/quality_decisions/review_chunks child rows
  │       - retries/duplicate saves update in place (no duplicates)
  │    get(review_id) / list_reviews(search, repository, status, dates, sort, page)
  │    delete(review_id) -> cascades to children
  │    distinct_repositories()
  ├─ BenchmarkRepository
  │    save(run) -> upsert benchmark_runs by run_id + replace benchmark_cases in one transaction
  │    get(run_id) / list_runs(limit) / delete(run_id) -> cascades to cases
  │    previous_run(run) -> previous run for same dataset_id + model
  │    metric_history(...) -> ordered metric series for persisted runs
  ├─ SettingsRepository
  │    get_all() / get(key) / set_many(dict) / delete(key) / delete_all()
  │       - rejects secret-like keys; validates against mutable specs
  └─ get_dashboard_stats(database) -> totals, severity counts, latest benchmark, recent rows
```

### Report pipeline (Phase 7)

```text
PersistedReview or BenchmarkRun (from SQLite)  /  plain dict  /  ReportDocument
  │
  ▼
reporting/report_builder.py
  ├─ build_review_report(record) -> ReportDocument(report_type="review", status/complete,
  │      metadata, repository, commits, model, config, summary, findings, rejected_findings,
  │      quality_decisions, agent_runs, chunks, understanding, counts, errors, limitations)
  └─ build_benchmark_report(run) -> ReportDocument(report_type="benchmark", status/complete,
         metadata, model, config, metrics, benchmark/cases, false_positives, false_negatives,
         counts, errors, limitations)
  ▼
render_json()      -> deterministic pretty JSON (parsed back via parse_json_report)
render_markdown()  -> readable report with status, severity-grouped findings, evidence, fixes,
                      rejected/quality decisions, agent/chunk status, metrics, errors, limitations
render_html()      -> single self-contained printable HTML file (inline CSS only, escaped
                      untrusted values, no scripts/external JS/CSS/CDN, status badges)
  ▼
report_formats(subject) -> {"json": ..., "markdown": ..., "html": ...}
  └─ used by Review History downloads, Reports page previews/downloads and Benchmark persisted export
```

### Repository page (Phase 2)

```text
Repository: reviewguard/ui/repository.py
  │
  │  Load repository
  │    ├─ Local Git  -> integrations/git_manager.py   LocalGitRepository(path)
  │    └─ GitHub     -> integrations/github_client.py GitHubClient(url, token)
  │         both implement the same RepositorySource interface:
  │           get_info() / list_branches() / list_commits() / resolve_commit() / get_diff()
  │
  │  Compare commits
  │    └─ integrations/repository.py compare_commits(source, base_ref, target_ref)
  │         1. source.resolve_commit(base_ref)    -> validates the base reference
  │         2. source.resolve_commit(target_ref)  -> validates the target reference
  │         3. same SHA? -> empty diff (no extra request)
  │         4. source.get_diff(base, target)      -> git-style unified diff text
  │              local : git diff --no-ext-diff --no-textconv --find-renames ...
  │              GitHub: GET /repos/{owner}/{repo}/compare/{base}...{target}
  │                      files[].patch -> unified diff text (github_files_to_unified_diff)
  │         5. analysis/diff_analyzer.py analyze_diff(raw_diff)
  │              -> CommitComparison(base, target, raw_diff, analysis)
  │
  ▼
ui displays metrics, the changed-files table and the HTML diff viewer
```

**Shared data model (`integrations/repository.py`)**

- `RepositoryInfo` (name, source, location, default branch, description, stars, web URL)
- `BranchInfo` (name, commit SHA, is_default)
- `CommitInfo` (SHA, title, author, date, message, optional web URL, `short_sha`)
- `CommitComparison` (resolved base + target commits, raw diff, `DiffAnalysis`)
- Exceptions: `RepositoryError` → `InvalidRepositoryError`, `InvalidCommitError`, `GitCommandError`; GitHub adds `GitHubError` → `GitHubNetworkError`, `GitHubRateLimitError`, `GitHubNotFoundError`, `GitHubApiError`.

**Diff analyzer (`analysis/diff_analyzer.py`)**

- `DiffLine` (kind, content, `old_line`, `new_line`), `DiffHunk` (`@@` header + lines), `ChangedSection` (contiguous added/removed lines with old/new ranges), `FileDiff` (paths, status, hunks, changed sections, added/removed counts, binary flag), `DiffAnalysis` (all files, grouped by status, totals, `is_empty`).
- Handles git-style unified diffs produced by both backends: new/deleted/modified/renamed files, binary files, mode-only changes, quoted/non-ASCII paths, paths with spaces, `\ No newline at end of file` markers, plain unified diffs without `diff --git` headers, and malformed hunks (logged and kept partially instead of crashing).

### AI review pipeline (Phase 3)

```text
AI Review panel: reviewguard/ui/review.py
  │  run_review(comparison, settings=..., model=..., source=...)
  ▼
agents/graph.py  run_review
  │  1. build_review_context(comparison)
  │       - validated FileIndex per changed file (base/target side line maps)
  │       - annotated diff text with base/target line numbers per line
  │         (default: full diff for chunk planning; legacy explicit max_diff_chars still truncates)
  │  2. empty diff? -> complete FinalReview with empty_diff=True and review_status=EMPTY, no model calls
  │  3. test_inspector.inspect_test_files(context, source)   (before the graph runs)
  │       - reads the repository file list + relevant test files at the target commit (read-only)
  │       - changed test files first, then existing test files related by file name
  │       - if inspection is incomplete: Test Coverage findings are downgraded to potential, limitation recorded
  │  4. StructuredLLM(client=OllamaClient) -> POST {OLLAMA_HOST}/api/generate (JSON format, temperature 0.1)
  │       - parse JSON, validate with Pydantic; on failure retry once with a repair instruction
  │  5. LangGraph StateGraph (linear):
  │
  │       change_understanding ─► security_review ─► error_handling_review
  │              ─► test_coverage_review ─► final_review
  │
  │       each agent validates its findings against the real diff before returning them
  │       each node records an AgentRun; an exception marks that agent FAILED and the graph continues
  │       an Ollama connection/HTTP error is fatal: that agent FAILED, remaining agents SKIPPED (no more model calls)
  │
  │  6. In the final_review node: dedup.deduplicate_findings + priority sort, assign IDs F-01, F-02, ...
  │       - runs even when an earlier agent failed, so already-validated findings are kept
  │       - validation rejects wrong paths/sides/lines or unmatched code evidence and counts them;
  │         if the evidence matches another diff line, the finding is relocated there
  │  7. Final Review Agent returns a summary, key risks, recommendations and assessments:
  │       - assessments may change severity/confidence and downgrade confirmed -> potential only
  │       - unknown finding IDs are ignored; no new findings can be added
  │       - if the final agent fails: earlier findings are kept, deterministic fallback summary + incomplete
  │  8. FinalReview(complete=not(failed_agents or skipped_agents), ...)
  │  9. Phase 7 persistence hook: _persist_review_result(...)
  │       - saves every status (COMPLETE/PARTIAL/FAILED/EMPTY) to SQLite transactionally
  │       - sets persistence_id on success; on failure logs error + sets persistence_error,
  │         never changes status/findings/complete
  ▼
ui/review.py renders the banner, metrics, summary, risks, recommendations, limitations,
agent runs, errors, findings by category, inspected test files and Change Understanding
```

### Diff chunking and recovery (Phase 4)

```text
run_review(comparison, settings=...)   # default max_diff_chars=None -> chunked path
  │
  ├─ 1. plan_diff_chunks(comparison.analysis,
  │         max_chunk_chars=REVIEW_CHUNK_MAX_CHARS, overlap_chars=REVIEW_CHUNK_OVERLAP_CHARS)
  │       - whole files are kept together when they fit the budget
  │       - otherwise whole hunks are kept together
  │       - a single oversized hunk is split at line boundaries, with optional overlap
  │       - every line keeps its original file path, kind and base/target line numbers
  │       - a single line larger than the budget is kept intact and flagged budget_exceeded
  │
  ├─ 2. small single non-oversized chunk -> same context/prompts/five calls as Phase 3
  │
  ├─ 3. for each chunk 1..N:
  │       - chunks with index > REVIEW_MAX_CHUNKS -> ChunkStatus.SKIPPED (no model calls)
  │       - build_chunk_review_context(...) shares base metadata + test inspection,
  │         contains only that chunk's files and is never accidentally truncated
  │       - multi-chunk prompts include "Diff chunk: N of M"
  │       - run the existing five-agent graph for the chunk
  │       - incomplete attempt? retry up to REVIEW_CHUNK_MAX_RETRIES extra times;
  │         earlier attempt errors are stored on the chunk as retry_errors
  │       - one chunk failing never stops the remaining chunks
  │       - chunk status:
  │           COMPLETED = all five agents completed on the final attempt
  │           PARTIAL   = final attempt incomplete but produced useful output
  │           FAILED    = final attempt incomplete with no useful output
  │
  ├─ 4. apply Final Review assessments per chunk and collect all drafted findings
  │       - deduplicate_entries across every chunk (keeps the best severity/confidence)
  │       - priority sort, assign fresh global IDs F-01, F-02, ...
  │       - per-chunk finding_count / duplicates_removed reflect the global outcome
  │
  ├─ 5. aggregate understanding, summary ("Chunk N: ..."), key risks, recommendations,
  │       agent runs, errors, failed/skipped agents and limitations
  │
  ├─ 6. review status:
  │       COMPLETE = every chunk COMPLETED and no failed/skipped agents
  │       PARTIAL  = not complete but some useful review output exists
  │       FAILED   = not complete and no useful review output exists
  │       EMPTY    = no changes in the comparison (complete, no chunks)
  │
  └─ 7. chunk/retry/skipped/error limitations are listed; complete is never True while
          any chunk is PARTIAL/FAILED/SKIPPED
```

### Review quality and false-positive reduction (Phase 5)

```text
after the five-agent pipeline for a chunk (single-chunk, multi-chunk or legacy max_diff_chars)
  │
  ├─ 1. agents/quality.py evaluate_finding(...)        [deterministic, no LLM calls]
  │       - file must be changed in the context; side and line must exist in the diff
  │       - quoted code evidence must match that line; path/evidence are canonicalised
  │         otherwise -> rejected at stage "evidence-validation" with an explanation
  │       - unchanged context-only line -> certainty=potential, confidence <= 0.40,
  │         severity one step down (recorded as an "adjusted" decision)
  │       - Missing Tests while test inspection is incomplete -> certainty=potential,
  │         confidence <= 0.50, inspection limitation recorded (stage "test-inspection")
  │       - non-Security confirmed finding with confidence < 0.50 -> potential
  │       - critical needs confirmed certainty + confidence >= 0.80; high on a potential
  │         non-Security finding needs confidence >= 0.50 (severity only reduces)
  │       - non-Security confidence < REVIEW_MIN_CONFIDENCE -> rejected with explanation
  │       - Security below threshold -> preserved, never downgraded solely for confidence
  │       - accepted finding -> "accepted" decision with original/adjusted snapshot
  │
  ├─ 2. duplicate/overlap detection (agents/dedup.py)
  │       - same file/side/line and same category or similar title/description; or
  │         same file/side/category on adjacent lines with similar wording/description
  │         or identical evidence (works across chunks)
  │       - keeps highest severity then confidence; removal records source and kept chunk
  │       - duplicate_decision() records original/kept snapshots and both chunk indices
  │
  ├─ 3. apply_max_findings(entries, REVIEW_MAX_FINDINGS)
  │       - keeps highest severity then confidence; excess findings become "trimmed"
  │         decisions with original value and explanation
  │
  └─ 4. final result
          - Global IDs F-01, F-02, ... assigned in priority order; source_chunk preserved
          - FinalReview.quality_decisions holds every action/explanation/attribution
          - quality rejections and trimming add limitations; chunk stats count both
            diff-validation and quality rejections plus trimmed findings
          - multi-chunk path applies quality per chunk, deduplicates globally, caps,
            then sorts/re-numbers; the legacy explicit max_diff_chars path uses the same layer
```

### Historical bug benchmarking (Phase 6, extended for persistence in Phase 7)

```text
Benchmark page: reviewguard/ui/benchmark.py
  │  load_dataset(path) -> benchmarking/dataset_loader.py
  │       validate schema/cases/SHAs/ranges, resolve repository path, SHA-256 fingerprint
  │  select cases + model -> run_benchmark(loaded, case_ids=..., settings=..., model=...)
  ▼
benchmarking/runner.py
  │  for each selected case (each case isolated in try/except):
  │    review_input = loaded.review_input(case)   # ONLY repository, base_commit, target_commit
  │    review, comparison = _run_review_phase(review_input, ...)
  │       └─ default: open local Git repo read-only, compare_commits(base, target),
  │          call existing agents/graph.run_review(comparison, settings, model, llm)
  │          (test/integration hooks can inject review_fn or llm_factory; no ground truth passed)
  │    case_result = build_case_result(case, review, comparison, ...)
  │       ├─ match_findings(findings, [case.ground_truth], ...)   # scoring phase only
  │       │     deterministic one-to-one + configurable rules + duplicate flags + explanations
  │       ├─ calculate_case_metrics(...) -> TP/FP/FN/TN, precision/recall/F1/proxy FPR
  │       ├─ status: completed / incomplete / failed / skipped; complete only when review complete
  │       └─ ground truth + fixing commit appear only in result metadata, never in prompts
  │  aggregate metrics only over completed cases; run COMPLETE only if every case completed
  │  reproducibility + non-secret config recorded; JSON saved atomically via result_store
  │  Phase 7: BenchmarkRepository.save(run) upserts run + cases into SQLite;
  │           failure -> run.persistence_error + logged warning, result/JSON unchanged
  ▼
ui/benchmark.py renders dataset overview, controls, banners/cards, HTML bar chart,
reproducibility/limitations expanders, case results, FP/FN summary tables,
history selector and JSON download, then persisted SQLite history/comparisons/metrics
```

**Benchmark error handling and limits**

- Invalid dataset paths/JSON/schema fail with a clear message (`BenchmarkDatasetError`) and never crash the page.
- A failing case (for example a review/LLM exception) is recorded as `failed` with error type/message; later cases still run. A disabled selected case is `skipped` and makes no model calls.
- An incomplete review (`PARTIAL`/`FAILED`/`EMPTY`, failed/skipped agents or chunks) becomes an `incomplete` case. Its partial scores are displayed per case but excluded from aggregate metrics; no incomplete run is reported as complete.
- JSON persistence failures are captured in `persistence_error` and shown as a warning without changing the review outcome; SQLite persistence failures are captured separately and also shown as a warning. History loading failures show a warning instead of crashing.
- Dataset fingerprint is the SHA-256 of canonical validated dataset JSON; reproducibility metadata includes app version, Python/platform/Git version, model, review settings, matching defaults, timestamps and case IDs (never secrets such as `GITHUB_TOKEN`).

### Pasted-code and GitHub PR review (Phase 8)

```text
Pasted Code page: reviewguard/ui/pasted_code.py
  │  input: source text, language (aliases -> canonical), optional file name, model
  │  run_pasted_code_review(code, language=..., file_name=..., settings=..., model=...)
  ▼
pasted_review.py
  │  prepare_pasted_code() -> analysis/code_loader.py
  │       validate non-empty, <= 100,000 chars, <= 5,000 lines, safe/<= 200-char file name,
  │       supported language; NEVER executes source
  │       -> synthetic unified diff for one added file (base SHA = 40 zeros,
  │          target SHA = SHA-256(language/path/content))
  │       -> analyze_diff() -> CommitComparison with exact pasted line numbers
  │  run_review(comparison, include_test_inspection=False, source=None,
  │             repository_info=RepositoryInfo(name=<file>, source="pasted-code"))
  │       -> same context validation, chunking, five agents, quality layer, persistence hook
  ▼
FinalReview (labelled Pasted code review) + SQLite review_type="pasted_code"; ui/review.py renders it

GitHub PR page: reviewguard/ui/github_pr.py
  │  input: repository URL + PR number (token from .env, never displayed)
  │  GitHubClient.get_pull_request() + list_pull_request_files()      [GET, GET ... pages]
  ▼
pr_review.py  run_pull_request_review()
  │  GitHubClient.pull_request_comparison() -> PullRequestInfo + CommitComparison
  │       base = PR base commit, target = PR head commit, raw diff from files[].patch
  │  run_review(comparison, source=client (optional test inspection),
  │             repository_info=RepositoryInfo(name="owner/repo", source="github-pr", location=pr.html_url))
  │       -> GETs only; never posts; findings validated against exact changed lines
  │  build_pr_review_preview(comparison, review, pull_request)
  │       - inline comment only when file has hunks and line exists on RIGHT/LEFT side
  │       - files_without_line_details -> fallback_to_summary=True, all findings in summary
  │       - unmapped findings listed in summary; incomplete review gets INCOMPLETE notice
  ▼
PullRequestReviewPreview (local; zero requests) + review_type="github_pr" saved to SQLite
  │
  │  UI: preview shown first; checkbox "I have reviewed this preview and confirm..." required
  ▼
publish_pr_review(client, preview, confirm=True)                [only when user confirmed]
  │  validation: PR number, non-empty body, event == "COMMENT", safe paths, line >= 1,
  │              side LEFT/RIGHT, non-empty comment bodies; confirm must be literal True
  ▼
GitHubClient.publish_pull_request_review(...) -> single POST /pulls/{n}/reviews
  │  without confirm=True -> GitHubConfirmationError BEFORE any network call
  │  errors typed + token redacted; never retried automatically
```

### Agent and storage models

- Agent draft models (what the model returns, validated leniently): `FindingDraft`, `FindingsDraft`, `ChangeUnderstandingDraft`, `FileSummaryDraft`, `FinalAssessment`, `FinalReviewDraft`.
- Agent final models: `ReviewFinding` (ID, category, title, description, file path, exact line, side, base/target line, severity, confidence, certainty, code evidence, recommended fix, source agent, `source_chunk`/`chunk_label`), `ChangeUnderstanding`, `AgentRun`, `AgentError`, `ChunkLineRange`, `ChunkRun`, `RejectedFinding`, `QualityDecision` and `FinalReview` (incl. `review_status`, `chunks`, `chunk_count`, `rejected_details`, `quality_rejected_findings`, `trimmed_findings`, `quality_decisions`, `persistence_id`, `persistence_error`).
- Storage models (`storage/models.py`): `PersistedReview`, `ReviewListItem`, `DashboardStats`, `SEVERITY_ORDER`, `utc_now_iso()`, with nested persisted child records for agent runs, findings, rejected findings, quality decisions and chunks; benchmark runs reuse the Phase 6 `BenchmarkRun`/`BenchmarkCaseResult` models.
- Report model (`reporting/report_builder.py`): `ReportDocument` with schema version, type, status/complete/label, metadata, summary, repository/commits, model/config, findings/rejected/quality decisions, agent/chunk runs, benchmark metrics/FP/FN, counts, errors and limitations.
- Enums: `Severity`, `FindingCategory`, `LineSide`, `Certainty`, `AgentStatus`, `ChunkStatus`, `ReviewStatus`, `QualityAction`, and the Phase 6 benchmark statuses.

**Error handling philosophy**

- `OllamaClient.check_connection()` **never raises**. A down server, a timeout, an HTTP error or invalid JSON all become a `ConnectionStatus` with `reachable=False` and a human-readable message, so the page keeps working.
- Lower-level methods (`get_version()`, `list_models()`) do raise typed errors (`OllamaConnectionError`, `OllamaResponseError`) for code that needs them.
- Repository backends raise typed `RepositoryError` subclasses. The Repository page catches them and shows a red error card; unexpected exceptions are logged with a full traceback and never crash the page.
- Storage operations raise typed `StorageError`/`DatabaseUnavailableError`/`StorageValidationError`; every page catches them and shows a friendly message/warning. Database failures never crash Streamlit and never change a completed review or benchmark result.
- Loading an invalid path, a folder that is not a Git repository, a repository with no commits yet, an unknown branch or an unknown commit reference all produce clear messages.
- Configuration problems and repository problems fall back to safe defaults with a logged warning.
- If the log file cannot be opened, the app still starts and logs to the console.
- AI review failures never crash the page: malformed model output is retried once, an agent that still fails is marked `failed` and the review becomes **incomplete**, an Ollama connection/HTTP error skips the remaining agents and marks the review **incomplete**, and findings already validated are kept. A failed review result always shows an explicit red **INCOMPLETE REVIEW** banner and lists the failed/skipped agents; the engine never reports a review as complete when an agent failed.

---

## Running the tests

The project uses Python's built-in `unittest`, so no extra test packages are needed. **All storage/reporting/UI tests use temporary test databases** (via `tempfile` and `phase7_ui_helpers.py`); the test-safety guards refuse the production database inside test processes. Never point tests at `data\reviewguard.db`.

**Non-UI tests** (config, Ollama client, diff analyzer, Git, GitHub, Phase 3/4/5 agent/pipeline/chunking/quality, Phase 6 benchmark, Phase 7 storage/reporting/integration, and Phase 8 pasted-code/PR review/integration — all use mocked HTTP/LLM responses, fake GitHub sessions, scripted structured LLM or temporary SQLite databases, so no live Ollama model, internet connection, GitHub request or GitHub write is needed):

```powershell
.\.venv\Scripts\python.exe -m unittest `
  tests.test_agent_schemas tests.test_agent_llm tests.test_agent_context tests.test_agent_prompts `
  tests.test_agents tests.test_agent_pipeline tests.test_chunking tests.test_chunked_review `
  tests.test_review_quality tests.test_benchmarking tests.test_storage tests.test_reporting `
  tests.test_phase7_integration tests.test_config tests.test_ollama_client `
  tests.test_diff_analyzer tests.test_git_manager tests.test_github_client `
  tests.test_pasted_code tests.test_pasted_review tests.test_pr_review tests.test_phase8_integration
```

Phase 7 and Phase 8 modules can also be run individually:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_storage
.\.venv\Scripts\python.exe -m unittest tests.test_reporting
.\.venv\Scripts\python.exe -m unittest tests.test_phase7_integration
.\.venv\Scripts\python.exe -m unittest tests.test_pasted_code
.\.venv\Scripts\python.exe -m unittest tests.test_pasted_review
.\.venv\Scripts\python.exe -m unittest tests.test_pr_review
.\.venv\Scripts\python.exe -m unittest tests.test_phase8_integration
```

**UI tests** use Streamlit's `AppTest` (an in-process simulation of the pages; no browser needed) and open several local servers/threads, so on a low-memory machine run each UI module in its own process with single-threaded numeric libraries. Always set a temporary folder for `TEMP`/`TMP` (for example `D:\rg-tmp`) so temporary databases and Git fixtures never land in the project folder:

```powershell
New-Item -ItemType Directory -Force D:\rg-tmp | Out-Null
$env:TEMP = "D:\rg-tmp"; $env:TMP = "D:\rg-tmp"; $env:PYTHONIOENCODING = "utf-8"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"; $env:VECLIB_MAXIMUM_THREADS = "1"

.\.venv\Scripts\python.exe -m unittest tests.test_repository_ui
.\.venv\Scripts\python.exe -m unittest tests.test_review_ui
.\.venv\Scripts\python.exe -m unittest tests.test_pasted_code_ui
.\.venv\Scripts\python.exe -m unittest tests.test_github_pr_ui
.\.venv\Scripts\python.exe -m unittest tests.test_benchmark_ui
.\.venv\Scripts\python.exe -m unittest tests.test_dashboard_ui
.\.venv\Scripts\python.exe -m unittest tests.test_history_ui
.\.venv\Scripts\python.exe -m unittest tests.test_reports_ui
.\.venv\Scripts\python.exe -m unittest tests.test_settings_ui
.\.venv\Scripts\python.exe -m unittest tests.test_benchmark_persisted_ui
.\.venv\Scripts\python.exe -m unittest tests.test_app_navigation_ui
```

A naïve `unittest discover` runs every test (including all AppTest UI tests) in a single process; that may run out of memory on a machine with very little RAM, which is why the UI tests are split one-per-process above. After verification, remove the temporary folder (`Remove-Item -Recurse -Force D:\rg-tmp`).

Compile check:

```powershell
.\.venv\Scripts\python.exe -m compileall -q app.py reviewguard tests
```

- The Ollama tests and GitHub client tests mock HTTP calls, so they pass without Ollama or internet access.
- The Git tests create **real temporary repositories** in your temp folder using the `git` command and are skipped automatically if Git is not installed.
- The UI tests cover the Repository page workflow, the AI Review panel, Benchmark page, Dashboard, Review History, Reports, Settings, persisted benchmark history and sidebar navigation, and need Git but no browser and no Ollama model. Integration tests run the **real** five-agent pipeline (with a scripted LLM) and benchmark runner (with a scripted LLM) against temporary local Git repositories and temporary SQLite databases.
- `tests\test_git_manager.py` covers valid/invalid repositories, sub-folders, relative paths, branches, commit history, invalid commit refs, commit comparisons, added/deleted/modified/renamed/binary files, line-number accuracy against real file contents, that repository-configured external diff helpers never run, and safe read-only `list_files`/`read_file`.
- `tests\test_github_client.py` covers URL parsing, request headers, optional token, not-found/server/invalid-JSON/network/timeout errors, 403/429 rate limits, branch pagination, empty repositories, commit resolution, the compare API, and mocked Git Trees / Contents API responses.
- `tests\test_agent_schemas.py`, `test_agent_llm.py`, `test_agent_context.py`, `test_agent_prompts.py` and `test_agents.py` cover Pydantic validation, JSON repair, prompts, finding validation/dedup/test inspection and each agent independently.
- `tests\test_agent_pipeline.py`, `test_chunking.py`, `test_chunked_review.py` and `test_review_quality.py` cover LangGraph order/failures/empty diffs, chunk planning/overlap/retries/skips, cross-chunk merge, statuses and all Phase 5 quality rules, decisions and caps.
- `tests\test_benchmarking.py` covers Phase 6 benchmark models and strict review-input/ground-truth separation, dataset validation/fingerprint/relative-path resolution, deterministic repository rebuild, configurable matching/duplicates/explanations, metrics/zero denominators/line-level TN proxy, runner single/selected/all runs, failure isolation, skipped disabled cases, incomplete review/empty diff handling, JSON save/load/list/export, reproducibility metadata, and a real five-agent pipeline leakage proof with a scripted LLM.
- `tests\test_storage.py` covers the 10-table schema, indexes, foreign keys and cascades, schema version tracking, missing-table repair, transaction rollback, invalid-directory/corrupt database handling, review CRUD round-trip, idempotent duplicate saves, COMPLETE/PARTIAL/FAILED/EMPTY preservation, validation before writes, parameterised search/filter/sort/pagination, benchmark idempotent save/history/previous-run/metric history, settings secret rejection and persistence, automatic `run_review()` persistence/idempotency/failure isolation, unavailable-database behavior and dashboard statistics.
- `tests\test_reporting.py` covers report builders for reviews and benchmarks, JSON round-trip validation, Markdown sections/status/severity grouping/evidence fences, HTML self-containment (no external JS/CSS/CDN/scripts), escaping of untrusted content (including script/HTML payloads in findings/evidence/benchmark data), print CSS, distinct status badges and `report_formats()` outputs.
- `tests\test_phase7_integration.py` covers mocked review → SQLite → retrieval → JSON/Markdown/HTML reports, mocked benchmark → SQLite/JSON → history/previous-run comparison and persisted report generation/reload.
- `tests\test_pasted_code.py` covers pasted-code validation (empty/blank, `None`, oversized characters/lines, invalid language, path traversal/overlong/unsafe file names), language aliases, synthetic added-file diff and exact line numbers, content-hash target SHA, and metadata that does not embed raw source.
- `tests\test_pasted_review.py` covers the mocked five-agent pasted-code pipeline, finding validation/rejection/relocation, labelled results, SQLite metadata/idempotency, report review-type metadata/rows and persistence-failure isolation.
- `tests\test_pr_review.py` covers PR metadata mapping, invalid PR numbers, paginated file listing, files without patches, `pull_request_comparison`, 401/403/404/rate-limit/500/network errors for private-repository access with token redaction in errors/logs/`repr`, mocked PR review previews, inline RIGHT/LEFT mapping, unmapped findings, safe summary-only fallback, incomplete/empty labelling, authenticated test-file inspection, confirmation-gate rejection with zero requests, validated confirmed POST payloads (`event: "COMMENT"`), publish errors, and SQLite persistence/idempotency/token exclusion/reports.
- `tests\test_phase8_integration.py` runs mocked repository, pasted-code and GitHub PR reviews into one temporary SQLite database and verifies review-type metadata, dashboard totals, JSON/Markdown/HTML reports distinguish the three review types, no tokens/raw diffs appear in reports or the SQLite file, and idempotency holds.
- `tests\test_pasted_code_ui.py` and `tests\test_github_pr_ui.py` cover the Phase 8 pages via AppTest: inputs, validation errors without engine/network calls, mocked result rendering and labels, persistence warnings, PR load/auth/not-found errors, preview + confirmation checkbox gate (publish without confirmation posts nothing), a confirmed publish sending one POST, failed publish redaction, summary-only fallback banner, no duplicate publish on repeat click and no token in rendered UI.
- `tests\test_benchmark_ui.py` covers the Phase 6 Benchmark page via AppTest, including that an empty SQLite database adds no extra persisted dataframe/download button.
- `tests\test_dashboard_ui.py`, `test_history_ui.py`, `test_reports_ui.py`, `test_settings_ui.py`, `test_benchmark_persisted_ui.py` and `test_app_navigation_ui.py` cover the Phase 7 pages (and Phase 8 review-type labels/navigation entries) with temporary databases: dashboard totals/empty/error states, history search/filter/sort/pagination/detail/downloads, report selection/previews/downloads/statuses, settings read-only rows/validation/save/apply/reset/error handling, persisted benchmark history/comparisons/case details/export, and navigation registration including **Pasted Code** and **GitHub PR**.
- `tests\test_config.py` covers Phase 4 chunking/recovery settings, Phase 5 quality settings, Phase 6 benchmark path settings and invalid-value fallbacks. Phase 7 temporary-database isolation is used by the storage, integration and UI tests through explicit temporary paths and in-memory test databases; the production database was never opened or created during verification.

---

## Logging

Logging is configured once in `reviewguard/logging_config.py`. Each module logs through `logging.getLogger(__name__)`, for example `reviewguard.ollama_client`, `reviewguard.integrations.*`, `reviewguard.analysis.diff_analyzer`, `reviewguard.ui.*`, `reviewguard.agents.*`, `reviewguard.benchmarking.*`, `reviewguard.storage.database`, `reviewguard.storage.migrations`, `reviewguard.storage.repositories`, `reviewguard.reporting.*` or the individual agent modules.

- **Console:** all messages at the configured `LOG_LEVEL`.
- **File:** `logs\reviewguard.log`, rotated at about 1 MB with up to 3 backups (`reviewguard.log.1`, `.2`, `.3`).
- **Format:** `2026-01-31 14:05:22 | INFO     | reviewguard.ollama_client | Ollama connection OK (...)`

Connection checks, missing models, invalid configuration values, opened repositories, commit comparisons (including file/line totals), failed comparisons and unexpected errors are all logged. AI reviews log each agent start/finish/status, rejected findings, malformed model answers and the repair retry, test-file inspection limits, incomplete reviews and skipped agents. Phase 4 logs chunk execution/retries/skips and a final summary; Phase 5 logs quality rejections and duplicate/overlap removals. Phase 6 logs dataset loading with fingerprint, saved benchmark runs, per-case statuses/metrics and failures (with tracebacks), skipped disabled cases and incomplete run warnings. Phase 7 logs database initialization/migrations, schema repair, idempotent review and benchmark saves, persistence failures (with exceptions and without changing review outcomes), settings saves/resets and report-generation errors. Phase 8 logs pasted-code validation errors/reviews, pull-request loading/review previews, private-repository/auth failures (redacted) and explicit publication attempts; tokens are redacted from error details and never logged (including client `repr`). Secrets (such as `GITHUB_TOKEN`) are never logged. For more detail set `LOG_LEVEL=DEBUG` in `.env` and restart.

---

## Troubleshooting

| Problem | What to do |
| --- | --- |
| Landing page says **"Could not reach Ollama"** | Start Ollama (`ollama serve`) or open the Ollama desktop app, then click **Re-check connection**. Check `OLLAMA_HOST` in `.env`. |
| Status says **"model ... is not installed"** | Run `ollama pull <model-name>` (for example `ollama pull llama3.2:1b`), then click **Re-check connection** or update the model on Settings / in the review field. |
| **"Model: Not ready"** although the model exists | Model names with a tag must match exactly (`llama3.2:1b` ≠ `llama3.2:7b`). Run `ollama list` and compare. Also check whether a Settings override changed the model. |
| Dashboard or history says the **database is unavailable** | Check `REVIEWGUARD_DB_PATH` points to a writable location (default `data\reviewguard.db`), make sure the path is not a directory or corrupt file, and check folder permissions. Move a corrupt `reviewguard.db` aside and restart to create a fresh database. |
| **No reviews/benchmarks appear on Dashboard/History/Reports** | Nothing has been persisted yet, or the app is using a different database path. Run a review/benchmark, confirm the database path shown on the page and in Settings/read-only configuration, and check `logs\reviewguard.log` for persistence warnings. |
| Review/benchmark completed but **was not saved to SQLite** | Open `logs\reviewguard.log`: the persistence error is logged and recorded on the result (`persistence_error`). The review/benchmark result itself is unchanged. Check that the database folder is writable and not locked/corrupt, then re-run or retry saving. Repeated saves with the same identity update the existing row instead of duplicating it. |
| Settings says **saved settings could not be set / database unavailable** | SQLite could not be opened. The read-only environment configuration still works; fix the database path/access and reload. Invalid values are rejected with the same validation rules as `.env`. |
| **Reset saved overrides** does not change a value | After resetting overrides, values fall back to `.env`/environment. If a value still differs, edit `.env` and restart the app. |
| Reports page shows **no persisted records** | Reports are built only from SQLite records. Run a review or benchmark first with a working database. |
| Review History search returns nothing | Search matches repository, commit SHA, model, summary and finding text. Check status/repository/date filters (dates are UTC `YYYY-MM-DD`) and clear the search or widen the date range. |
| Repository page says **"Path does not exist"** / **"is not a Git repository"** | Check the folder path. The folder (or one of its parents) must contain a `.git` folder. Create a repository with `git init` in that folder first. |
| Repository page says **"Git is not installed"** | Install Git from <https://git-scm.com/downloads>, make sure `git --version` works in a new terminal, then restart the app. |
| Repository loads but shows **"No commits found"** | The repository has no commits yet. Create a first commit (`git add -A`, `git commit -m "Initial commit"`) and load it again. |
| **"Unknown commit reference"** | Type a reference that exists in the repository (byte-for-byte), such as a SHA shown in the Recent commits table, a branch name, a tag or `HEAD~1`. Local repositories list local branches only. |
| GitHub error **"rate limit exceeded"** | Unauthenticated GitHub allows 60 requests per hour per IP address. Wait until the reset time shown in the message, or add a `GITHUB_TOKEN` to `.env` (5,000 requests/hour) and restart the app. |
| GitHub error **"HTTP 401"** or **"HTTP 403"** | Check the repository URL and the `GITHUB_TOKEN` in `.env`. Without a token only public repositories work; private repositories need a token with `'repo'` scope (classic) or equivalent fine-grained read access. With a token, HTTP 401 means it is invalid/expired and HTTP 403 (with remaining requests) means missing permissions/scope or an organization approval requirement. Restart the app after editing `.env`. Tokens are never displayed and are redacted from error messages. |
| GitHub error **"not found"** | Check the URL and PR number. Private repositories and renamed/deleted repositories are not accessible without authentication, and GitHub reports private repositories without a valid token as not found. Add a `GITHUB_TOKEN` with `'repo'` access to `.env` and restart. |
| GitHub PR page says **load failed / "InvalidRepositoryError"** | Enter a github.com URL such as `https://github.com/owner/repo` and a positive pull-request number. GitHub Enterprise hosts, other hosts and malformed URLs are rejected before any request. |
| GitHub PR publish says **"Explicit confirmation is required"** | Tick the confirmation checkbox after reviewing the local **GitHub submission preview (not published)**, then click **Publish review to GitHub** again. Nothing is ever sent to GitHub automatically; a new review/preview resets the checkbox. |
| GitHub PR publish says **"The review was not published"** | The token is missing, lacks pull-request write permission, the PR changed after loading or GitHub refused the request. Any token text is redacted. Reload the PR and review again, and check the token's repository access; a confirmed retry creates a new review, and comments already posted are not deleted by the app. |
| GitHub PR preview says **"Inline comments were disabled"** | At least one changed file has no line-by-line patch (binary, very large or GitHub-omitted patch). The preview falls back safely to a summary-only review body so no line locations are invented. Nothing is lost: every finding is listed in the summary body. |
| Pasted Code page says **"Pasted-code input error"** | The pasted text is empty, exceeds 100,000 characters or 5,000 lines, the file name is too long or contains `..`, or the language is unsupported. Shorten the snippet or pick another file name/language. No model call is made for invalid input. |
| GitHub error **"Could not connect"** / timeout | Check your internet connection or proxy and try again. The app stays usable with local repositories and pasted-code reviews. |
| A file shows **"no line-by-line diff is available"** | It is a binary file, a mode-only change, or GitHub omitted the patch because the change is too large. Counts and file status still come from the repository. |
| A rename shows as deleted + added | Git detects renames heuristically (by default when at least 50% of the content is similar). If a file changed too much, Git reports it as a separate deletion and addition. This is normal git behaviour. |
| Review shows **"INCOMPLETE REVIEW"** | At least one agent or chunk failed, was skipped, or was not attempted because `REVIEW_MAX_CHUNKS` was reached, so the result is **not** a complete review (persisted as `PARTIAL` or `FAILED`). Open the **Agent errors** expander (if present) and check `logs\reviewguard.log`. A common cause is a model answer that was not valid JSON. Re-run the review or try another installed model; failed chunks are retried when `REVIEW_CHUNK_MAX_RETRIES` is greater than 0. |
| Review error mentions **"Could not connect"** or **"HTTP 404"** / model not found | Check that `ollama serve` is running and that the model typed in **Ollama model for this review** (or set on Settings) is installed (`ollama list`). Pull it with `ollama pull <model>` or type an installed model name. |
| Review takes a long time or **times out** | Local models are slow, especially five calls in a row per chunk, and a large diff can need several chunks. Use a small model (`llama3.2:1b`), close other memory-heavy programs, raise `OLLAMA_REVIEW_TIMEOUT_SECONDS`, increase `REVIEW_CHUNK_MAX_CHARS` (fewer, larger chunks if the model's context allows) or lower `REVIEW_MAX_CHUNKS` to bound the work (chunks beyond the limit are reported as skipped and the review is incomplete). The review stops calling Ollama for a chunk after a connection/timeout error and reports the result as incomplete. |
| Missing Tests findings say **"Potential risk"** although the model was sure | Test file inspection was incomplete (no test files could be read, a file was truncated, the 8-file cap was hit, or a GitHub tree was truncated), or the Phase 5 quality layer capped the finding. The **Limitations** box explains why. Findings are downgraded on purpose so the review never claims tests are missing without inspecting them. |
| Findings were **rejected below the confidence threshold** | Non-Security findings with confidence below `REVIEW_MIN_CONFIDENCE` (default 0.35) are rejected with an explanation; Security findings are preserved. Check the rejection details/quality decisions, or lower `REVIEW_MIN_CONFIDENCE` in `.env`/Settings if you want to see more low-confidence suggestions. |
| Fewer findings than expected and **trimmed** appear in the limitations | More accepted findings were produced than `REVIEW_MAX_FINDINGS` (default 50) allows. The highest severity then confidence findings are kept; raise `REVIEW_MAX_FINDINGS` in `.env`/Settings to show more. |
| Limitations mention the **diff was truncated** | The caller explicitly passed a legacy `max_diff_chars` limit, so only the first part of the annotated diff was reviewed. Default `run_review` calls chunk large diffs instead of truncating them; increase `REVIEW_CHUNK_MAX_CHARS`/`REVIEW_MAX_CHUNKS` if chunks were skipped, or compare a smaller range of commits. |
| Limitations mention **chunk was skipped** or a **configured chunk budget** | More chunks were needed than `REVIEW_MAX_CHUNKS` allows (the listed tail chunks were not reviewed), or a single diff line was larger than `REVIEW_CHUNK_MAX_CHARS` (it is shown in full without truncation). Raise the relevant setting and re-run. |
| Review panel says **"Please enter an Ollama model name"** | The model field is empty or only spaces. Type an installed model such as `llama3.2:1b` and click **Run AI review** again. |
| Benchmark page says **"Benchmark dataset could not be loaded"** | Check `BENCHMARK_DATASET_PATH` and the path entered on the page. Relative paths resolve from the project root; repository paths inside the dataset resolve from the dataset folder. Run the `test_benchmarking` tests or `benchmarks\build_local_benchmark_repo.py --force` to verify the default dataset/repository SHAs. |
| Benchmark case is **skipped** | The case has `enabled: false` in the dataset. Disabled cases are never sent to the review pipeline and are counted as skipped in an incomplete run. |
| Benchmark shows **INCOMPLETE BENCHMARK RUN** or **FAILED** | At least one case was incomplete, failed or skipped, so the run is not complete and aggregate metrics cover only completed cases. Open the case expander and **Run errors** expander, check `logs\reviewguard.log`, verify Ollama/model availability for real runs, and re-run. Persisted history keeps the incomplete status visible. |
| Benchmark run has **no saved JSON / could not be saved** | Check that `BENCHMARK_RESULTS_DIR` is writable; the review result is still shown and the save error appears as a warning (`persistence_error`). Check SQLite availability too for the separate persisted-history warning. |
| Benchmark shows **"No benchmark runs have been persisted to SQLite yet"** | SQLite history is empty for the configured database path. Run a benchmark (or check that the app uses the expected `REVIEWGUARD_DB_PATH`); persisted runs appear automatically after completion. |
| HTML report opens with no styling/interactivity | HTML reports are intentionally offline and self-contained with inline CSS only (no JavaScript or CDN assets); they are meant for reading/printing, not interactive dashboards. |
| Changes to `.env` have no effect | Restart the Streamlit app. Settings overrides saved in SQLite take precedence over `.env` for the eight mutable settings; use **Reset saved overrides** on Settings or edit `.env` and restart. |
| Port 8501 is already in use | Run with another port: `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502` |
| PowerShell will not run `Activate.ps1` | Skip activation and use `.\.venv\Scripts\python.exe ...` as shown above. |
| Tests fail creating temporary files or databases | Make sure `TEMP`/`TMP` point to an existing writable folder (for example `D:\rg-tmp`) and run UI test modules one per process on low-memory machines. Tests never use the production database. |
| Something looks broken | Read `logs\reviewguard.log`, and run the unit tests to see which module is the problem. |

---

## Roadmap

| Phase | Focus | Status |
| --- | --- | --- |
| **Phase 1** | Project foundation: structure, venv, configuration, logging, landing page, Ollama status check | ✅ Complete |
| **Phase 2** | Git repository integration: local Git + public GitHub via REST, branches, commit history, commit comparison, diff analysis with accurate line numbers, Repository page | ✅ Complete |
| **Phase 3** | Multi-agent AI review engine: Change Understanding, Security Review, Error Handling Review, Test Coverage Review and Final Review orchestrated with LangGraph; Pydantic-validated findings checked against the real diff; test-file inspection; AI Review panel on the Repository page | ✅ Complete |
| **Phase 4** | Large codebase chunking and recovery: split large parsed diffs into overlapping chunks, independent five-agent review per chunk, configurable retries, continue after chunk failure, explicit chunk statuses/skipped chunks, cross-chunk merge/dedup, review statuses (`COMPLETE`/`PARTIAL`/`FAILED`/`EMPTY`) | ✅ Complete |
| **Phase 5** | Review quality and false-positive reduction: deterministic evidence validation, confidence/severity calibration, minimum-confidence thresholds, Security preservation, duplicate/overlap detection, maximum finding caps, explainable quality decisions and chunk attribution | ✅ Complete |
| **Phase 6** | Historical bug benchmarking: deterministic synthetic benchmark repository and three bug cases, strict review-input/ground-truth separation, configurable explainable one-to-one matching, TP/FP/FN/TN and precision/recall/F1/proxy-FPR metrics with documented zero-denominator rules, per-case failure isolation and statuses, JSON run history/reproducibility metadata and the Benchmark page | ✅ Complete |
| **Phase 7** | Dashboard, SQLite persistence and reports: 10-table local SQLite schema with migrations, transactions and cascades; automatic idempotent review/benchmark persistence with failure isolation; JSON/Markdown/offline-HTML reports; Dashboard, Review History, persisted Benchmark history, Reports and Settings pages; extended navigation and shared UI helpers | ✅ Complete |
| **Phase 8** | Final product completion and v1.0.0 release: pasted-code review (validated, never executed, language selection, labelled results), GitHub pull request review with local preview and explicit confirmation-gated `COMMENT` publication, private repository support with secure token redaction and clear auth/permission errors, new **Pasted Code** and **GitHub PR** pages, review-type-aware persistence/reporting/history, tests, docs and version `1.0.0` | ✅ Complete |
| **Future** | Possible follow-up ideas (not part of v1.0.0): GitHub Enterprise Server, OAuth sign-in, multi-user/remote storage, additional languages, richer benchmark datasets | Planned (not started) |

**Phases 1–8 are complete at version 1.0.0.** ReviewGuard AI 1.0.0 covers local Git and GitHub repository reviews (public and private), pasted-code reviews, five-agent chunked and quality-filtered reviews, a deterministic historical-bug benchmark, local SQLite persistence, review-type-aware JSON/Markdown/HTML reports, a Dashboard, Review History, a Reports page, safe Settings, and GitHub PR review previews with confirmation-gated publication. `analysis/code_loader.py` implements pasted-code validation and synthetic-diff loading (it is no longer a placeholder), and `reviewguard/reporting/` implements report building and rendering as documented above. No code is ever executed, no paid AI API is used, and `.env` secrets are never displayed, logged, stored or exported.

---

**ReviewGuard AI** · Runs locally with Ollama · No paid AI APIs
