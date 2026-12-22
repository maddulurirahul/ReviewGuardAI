# Historical Bug Benchmark (Phase 6)

This folder contains the deterministic synthetic benchmark used by the
**Benchmark** page in ReviewGuard AI. The benchmark runs the existing
five-agent `run_review()` pipeline on historical-style bug cases, then scores
the accepted findings against ground truth with transparent, configurable
matching and metrics.

No code from a benchmark repository is executed. The review pipeline reads the
annotated diff (and relevant test files) as text only, exactly like a normal
Repository-page review.

## Folder layout

```text
benchmarks/
├── README.md                              # This document
├── build_local_benchmark_repo.py          # Rebuilds and verifies the synthetic repository
├── datasets/
│   └── local_bug_benchmark.json           # Three-case benchmark dataset (schema v1)
├── repositories/
│   └── local_history_benchmark/           # Generated deterministic Git history
└── results/                               # Created at runtime: saved benchmark run JSON files
```

`BENCHMARK_DATASET_PATH` and `BENCHMARK_RESULTS_DIR` in `.env` override the
default dataset file and results folder. Relative paths are resolved from the
project root.

## Dataset cases

The default dataset (`local-history-benchmark`) contains three enabled cases:

| Case ID | Synthetic bug | File / line | Ground-truth category | Severity |
| --- | --- | --- | --- | --- |
| `division-by-zero` | `divide(a, b)` divides by `b` without checking for zero | `calculator.py:2` | Error Handling | high |
| `unsafe-shell-command` | `run_shell()` concatenates input into `os.system("echo " + user_input)` | `shell_runner.py:5` | Security | critical |
| `off-by-one-indexing` | `page_items()` returns `items[start:end + 1]`, one item too many | `pagination.py:3` | Bugs | medium |

Each case has separate `review_input` and `ground_truth` objects:

- **`review_input`** contains only `repository`, `base_commit` and
  `target_commit`. This is all the review phase receives.
- **`ground_truth`** contains the fixing commit (`fix_commit`), expected file
  and line range, category, severity, explanation and optional matching rules.
  It is scoring metadata only and is used strictly after a review finishes.

The base, evaluated and fixing commits must be valid 40-character SHA-1 values;
the base and evaluated commits must differ, and the fixing commit must be
distinct from both. Unknown extra fields are rejected by the Pydantic models.
The reported dataset fingerprint is the SHA-256 of the canonical validated
dataset JSON (sorted keys, compact separators).

## Deterministic repository rebuild

The generated repository is checked in at
`benchmarks/repositories/local_history_benchmark`. It is built from fixed
source files, fixed author/committer identity (`ReviewGuard Benchmark
<benchmark@reviewguard.local>`) and fixed UTC timestamps, with system/global
Git configuration ignored and signing disabled. Rebuilding produces identical
SHAs on every machine:

```powershell
.\.venv\Scripts\python.exe benchmarks\build_local_benchmark_repo.py --force
```

The script prints the rebuilt SHAs and verifies that every dataset case's
`base_commit`, `target_commit` and `fix_commit` match the rebuilt history. If
anything differs it exits non-zero. The script never runs anything from the
generated repository; it only writes files and runs `git init/add/commit`.

Synthetic history (oldest → newest):

1. `Initial benchmark repository` (base for the division-by-zero case)
2. `Introduce division helper without zero handling` ← evaluated bug
3. `Handle division by zero in divide` ← fixing commit (never reviewed)
4. `Add shell runner with unsafe command construction` ← evaluated bug
5. `Use subprocess argument list in shell runner` ← fixing commit (never reviewed)
6. `Add pagination helper with off-by-one end index` ← evaluated bug
7. `Fix pagination end index` ← fixing commit (never reviewed)

## Review / ground-truth separation

The runner (`reviewguard/benchmarking/runner.py`) is deliberately split into
two phases per case:

1. **Review phase** — `_run_review_phase` receives only a
   `BenchmarkReviewInput` (`repository`, `base_commit`, `target_commit`). It
   compares those two commits read-only and calls the existing five-agent
   `run_review()`. Ground truth, the fixing commit, its commit message and
   ground-truth explanations are never placed in the review context, prompts
   or model calls.
2. **Scoring phase** — `build_case_result` combines the finished review with
   the case's ground truth to run matching and calculate metrics.

The leakage rule is verified by a real-pipeline test with a scripted LLM that
inspects every system/user prompt: the fixing commit SHA and short SHA, commit
title, fixing diff text and ground-truth explanation marker never appear in
any prompt. Ground truth appears only in saved benchmark result metadata.

## Matching

`reviewguard/benchmarking/matcher.py` produces deterministic, explainable
one-to-one decisions. A prediction can be selected at most once and each
ground truth can be matched at most once. Candidate pairs must satisfy:

1. the same normalized file path (case/prefix tolerant for `./`, `\` and path
   case),
2. line distance within `line_tolerance` of the ground-truth line range,
3. category compatibility (`require_category_match` can be disabled per ground
   truth; `category_compatibility` maps an expected category to extra allowed
   predicted categories),
4. token-Jaccard text similarity between the finding title + description and
   the ground-truth explanation of at least `min_text_similarity`.

Candidates are ranked by score (text similarity plus proximity bonus), then
closest line, highest similarity and stable indices, and selected greedily.
Each matched decision records both locations/categories, line distance, text
similarity, score and a human-readable `reason`. Unmatched predictions are
false positives and carry explanations for each ground truth (file mismatch,
line tolerance, category mismatch, text similarity, or that the ground truth
was already matched). Unmatched ground truths are false negatives with the
ground-truth location and rejection reasons for nearby predictions.

Extra predictions with the same normalized file, line, side and category as an
earlier prediction are flagged as duplicates. Only the extra copies are counted
in `duplicate_predictions`; the first copy remains an ordinary matched
prediction or false positive. This makes duplicate prediction behavior visible
without hiding duplicates or double-counting FPs.

Default matching rules: `line_tolerance=1`, `min_text_similarity=0.1`,
`require_category_match=true`. Each ground truth can override these with its own
`matching` object; omitted rules fall back to the runner's `default_matching`.

## Metrics and zero-denominator rules

For each completed case and for the aggregate of completed cases:

- **TP** = matched ground truths (one-to-one matches)
- **FP** = unmatched predictions (including extra duplicate predictions)
- **FN** = unmatched ground truths
- **TN** = eligible changed lines outside ground-truth locations that are not
  flagged by accepted findings (line-level proxy)
- **Precision** = `TP / (TP + FP)`
- **Recall** = `TP / (TP + FN)`
- **F1** = `2 * Precision * Recall / (Precision + Recall)`
- **FPR** = `FP / (FP + TN)`

Zero denominators are reported as `0.0`: no positive predictions gives
precision `0.0`; no ground truth gives recall `0.0`; zero precision + recall
gives F1 `0.0`; no negative cases gives FPR `0.0`.

**TN/FPR proxy limitation:** eligible changed lines are added target lines and
removed base lines in the diff. Ground-truth line ranges are excluded from the
non-ground-truth eligible pool; any accepted finding that points at a remaining
eligible line marks it as flagged and removes it from TN. This is a transparent
line-level proxy designed for these synthetic fixtures, not a universal
code-review false-positive rate. Metrics are also based on a small synthetic
dataset and do not prove general real-world review quality.

## Runner behavior and statuses

`run_benchmark()` supports a single case (`case_id`), selected cases
(`case_ids`) or all enabled cases (default). Disabled cases that are explicitly
selected are reported as `skipped` and never enter the review phase; the default
all-cases run includes only enabled cases.

Each case is isolated: an exception in one case becomes a `failed` case result
and remaining cases still run. Case statuses are `completed`, `incomplete`,
`failed` and `skipped`:

- a case is `completed` only when the five-agent review is complete and the
  case was scored; only completed cases contribute to aggregate metrics,
- an incomplete review (`PARTIAL`/`FAILED`/`EMPTY` or incomplete test
  inspection) is recorded as `incomplete` with partial metrics visible on the
  case but excluded from the aggregate,
- failed cases and skipped disabled cases have zero metrics and no matching.

A run is `complete` only when every case in the run completed. A run with no
failures but some incomplete/skipped cases is `incomplete`; if no case completed
and at least one failed/skipped/incomplete, it is `failed` or `incomplete` as
appropriate, and `complete` is always `False`. Incomplete/failed runs are never
reported as successful. `run_summary_lines()` and the UI show an explicit
warning for them.

Results are saved as one JSON file per run under `BENCHMARK_RESULTS_DIR`
(atomic write, safe run-ID validation, malformed history files skipped with a
warning). Persistence failures are recorded in `persistence_error` without
changing the review outcome. Saved results include the dataset fingerprint and
path, model, timestamps, configuration, scored case IDs, run status and
non-secret reproducibility metadata (app/Python/platform/Git versions, review
settings and default matching rules). Secrets such as `GITHUB_TOKEN` are never
written.

## Using the Benchmark page

1. Start the app and open **🧪 Benchmark** in the sidebar.
2. Confirm the dataset path (defaults to `BENCHMARK_DATASET_PATH`); the page
   shows the validated cases, fingerprint and ground-truth locations.
3. Select one or more cases, enter an installed Ollama model (for example
   `llama3.2:1b`) and click **Run selected benchmark cases**.
4. Inspect the completed/incomplete banner, TP/FP/FN/TN cards, Precision,
   Recall, F1 and FPR, the metric bar chart, case results table, per-case
   expanders (findings, matching explanations, limitations) and the
   false-positive / false-negative summary tables.
5. Download the run as JSON, or select any saved run from **Benchmark history**
   to inspect it. Incomplete/failed runs remain visibly incomplete in history.
6. **Persisted benchmark history (SQLite)** (Phase 7) lists runs saved
   automatically to the local SQLite database (`REVIEWGUARD_DB_PATH`, default
   `data/reviewguard.db`), with metric history, previous-run comparison for the
   same dataset and model, persisted case details and a gated JSON export.
   SQLite persistence failures are recorded separately from JSON
   `persistence_error` and shown as a warning without changing the result.

Running the benchmark from the UI uses the local Ollama server only; no paid
API is called. Automated tests use scripted structured LLM responses and never
require Ollama.

Phase 8 / v1.0.0 does not change benchmark datasets, matching, metrics,
history or scoring. Benchmark reports remain a distinct report type
(`benchmark`) in the shared reporting layer, separate from repository,
pasted-code and GitHub pull-request review reports.

## Limitations

- The default benchmark has three small synthetic bug cases with deterministic
  diffs; it is a regression/benchmarking aid, not a comprehensive benchmark.
- Matching is lexical/proximity based (token Jaccard + line tolerance + optional
  category compatibility); differently worded findings can be missed and
  matching rules are intentionally configurable per ground truth.
- FPR/TN use the line-level proxy described above and are not comparable to a
  universal code-review false-positive rate.
- Review results depend on the local model; incomplete or failed reviews are
  excluded from aggregate metrics and are never reported as complete runs.
