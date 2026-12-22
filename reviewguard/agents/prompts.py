"""Structured prompts used by the Phase 3 review agents.

All prompts share the same rules (JSON only, real diff lines only, exact line
numbers, no invented findings). Each agent adds its own focus and JSON shape.
Keeping prompts in one module makes them easy to read, review and improve
without touching the orchestration logic.
"""

from __future__ import annotations

from reviewguard.agents.context import ReviewContext, TestInspection
from reviewguard.agents.schemas import ChangeUnderstanding, FindingCategory, ReviewFinding

ANNOTATED_DIFF_LEGEND = (
    "How to read the annotated diff below:\n"
    "Every code line starts with its line number in the base (old) file and the target (new) file, "
    "then the diff marker and the code.\n"
    "  '+' means the line was added in the target; it only has a target line number.\n"
    "  '-' means the line was removed from the base; it only has a base line number.\n"
    "  ' ' means unchanged context around a change; it has both numbers.\n"
    "Example: '  base:   3 target:   - | - old_code' is base line 3, removed.\n"
    "Example: '  base:   - target:  14 | + new_code' is target line 14, added.\n"
    "A line formatted as 'base:   -' has no base line number, and 'target:   -' has no target line number."
)

COMMON_JSON_RULES = (
    "Rules:\n"
    "1. Reply with ONE JSON object only. No markdown code fences and no text outside the JSON.\n"
    "2. Only report issues supported by the diff shown below. Never invent files, line numbers, "
    "code, error messages or behaviour you cannot see.\n"
    "3. Use exact file paths from the changed files list. Do not add prefixes like 'a/' or 'b/'.\n"
    "4. Use the exact line number shown in the annotated diff for the side you reference: "
    "side='target' with a target line number (added or context line), or side='base' with a base "
    "line number (removed or context line).\n"
    "5. 'code_evidence' must be code copied from that exact diff line (without the line-number prefix).\n"
    "6. Use certainty='confirmed' ONLY when the defect is clearly provable from the code shown. "
    "Use certainty='potential' for risks, assumptions, missing context or style concerns.\n"
    "7. 'severity' is one of: info, low, medium, high, critical. 'confidence' is a number from 0 to 1.\n"
    "8. If there is nothing relevant to report, return an empty findings list. Do not invent issues.\n"
)

FINDING_OBJECT_EXAMPLE = """{
      "title": "Short specific title",
      "description": "What is wrong and why it matters, based only on the code shown.",
      "file_path": "path/to/changed_file.py",
      "side": "target",
      "line": 14,
      "category": "Security",
      "severity": "high",
      "confidence": 0.85,
      "certainty": "confirmed",
      "code_evidence": "exact code from that line",
      "recommended_fix": "Concrete change that fixes or reduces the issue."
    }"""

FINDINGS_RESPONSE_EXAMPLE = (
    '{\n  "findings": [\n    ' + FINDING_OBJECT_EXAMPLE + "\n  ],\n"
    '  "notes": "Optional short note about what you looked at."\n}'
)


# ---------------------------------------------------------------------------
# Shared context rendering
# ---------------------------------------------------------------------------
def render_comparison_header(context: ReviewContext) -> str:
    """Describe the two commits and the size of the change."""
    analysis = context.analysis
    header = (
        f"Base commit: {context.base_label} - {context.base_title}\n"
        f"Target commit: {context.target_label} - {context.target_title}\n"
        f"Changed files: {len(analysis.files)} | added lines: {analysis.total_added_lines} | "
        f"removed lines: {analysis.total_removed_lines}\n"
        f"Changed file paths: {', '.join(context.changed_paths) or '(none)'}\n"
    )
    if context.is_multi_chunk:
        header += (
            f"Diff chunk: {context.chunk_index} of {context.chunk_count}. "
            "Only the files/lines in this chunk are shown; other chunks are reviewed separately.\n"
        )
    if context.diff_truncated:
        header += (
            "NOTE: The diff was too large and has been truncated. Only review the lines shown; "
            "the final report will state that the diff was truncated.\n"
        )
    return header


def render_diff_section(context: ReviewContext) -> str:
    return (
        f"{ANNOTATED_DIFF_LEGEND}\n\n"
        "ANNOTATED DIFF:\n"
        f"{context.annotated_diff}\n"
    )


def render_understanding(context: ReviewContext, understanding: ChangeUnderstanding | None) -> str:
    """Summary from the Change Understanding Agent for the later agents."""
    if understanding is None:
        return "CHANGE UNDERSTANDING: not available (the Change Understanding Agent did not complete).\n"
    lines = [
        "CHANGE UNDERSTANDING FROM THE PREVIOUS AGENT:",
        f"Purpose: {understanding.purpose}",
    ]
    if understanding.important_changes:
        lines.append("Important changes:")
        lines.extend(f"- {item}" for item in understanding.important_changes)
    if understanding.file_summaries:
        lines.append("File summaries:")
        lines.extend(
            f"- {summary.file_path} ({summary.change_type or 'changed'}): {summary.summary}"
            for summary in understanding.file_summaries
        )
    return "\n".join(lines) + "\n"


def render_test_inspection(inspection: TestInspection, context: ReviewContext) -> str:
    """Describe which test files were inspected and show their content with line numbers."""
    lines = ["TEST INSPECTION (existing tests in the target commit):"]
    if not inspection.inspected_files and not inspection.complete:
        lines.append(
            "Existing test files could NOT be inspected. Do NOT claim that tests are missing. "
            "You may only suggest test cases for the changed behaviour based on the diff, and every "
            "such finding must use certainty='potential'."
        )
        for limitation in inspection.limitations:
            lines.append(f"Limitation: {limitation}")
        return "\n".join(lines) + "\n"

    lines.append(f"Repository files listed at target commit: {inspection.repository_file_count}")
    if inspection.changed_test_files:
        lines.append("Test files changed in this diff: " + ", ".join(inspection.changed_test_files))
    else:
        lines.append("Test files changed in this diff: none")
    lines.append("Changed source files and their related existing test files:")
    for source_path, tests in inspection.source_test_map:
        lines.append(f"- {source_path}: {', '.join(tests) if tests else 'no matching test file found in the repository file list'}")
    for limitation in inspection.limitations:
        lines.append(f"Limitation: {limitation}")

    if inspection.inspected_files:
        lines.append("")
        lines.append("Inspected test file contents (line numbers included):")
        for test_file in inspection.inspected_files:
            note = " (truncated)" if test_file.truncated else ""
            lines.append(f"=== {test_file.path} ({test_file.line_count} lines){note} ===  reason: {test_file.reason}")
            for number, content in enumerate(test_file.content.splitlines(), start=1):
                lines.append(f"{number:>4}: {content}")
    else:
        lines.append(
            "No matching test file was found for the changed source files in the repository file list. "
            "Missing-test findings are allowed but use certainty='potential' unless the diff proves a test gap."
        )
    return "\n".join(lines) + "\n"


def render_findings_for_final_review(findings: list[ReviewFinding]) -> str:
    """Candidate findings (with temporary IDs) shown to the Final Review Agent."""
    if not findings:
        return "CANDIDATE FINDINGS: none.\n"
    lines = ["CANDIDATE FINDINGS (these are the only findings that exist):"]
    for finding in findings:
        lines.append(
            f"- {finding.id} | {finding.category.value} | severity={finding.severity.value} | "
            f"confidence={finding.confidence:.2f} | certainty={finding.certainty.value} | "
            f"{finding.file_path}:{finding.line} ({finding.side.value} side) | "
            f"base_line={finding.base_line} target_line={finding.target_line} | "
            f"from {finding.source_agent}"
        )
        lines.append(f"  Title: {finding.title}")
        lines.append(f"  Description: {finding.description}")
        lines.append(f"  Code evidence: {finding.code_evidence}")
        lines.append(f"  Recommended fix: {finding.recommended_fix}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Agent system prompts
# ---------------------------------------------------------------------------
CHANGE_UNDERSTANDING_SYSTEM = f"""You are the Change Understanding Agent of ReviewGuard AI, a code review assistant.
Your job is to understand a Git diff and explain:
- the overall purpose of the changes,
- what changed in each affected file,
- the most important changes,
- potentially risky modifications (only when supported by the code shown).

{COMMON_JSON_RULES}
For the Change Understanding Agent:
- 'risk_findings' uses the same finding object format as other agents. Use category 'Bugs' for
  likely defects or 'General Suggestions' for maintainability/design risks. Leave it empty if none.
- Summarise every changed file you can, using its exact path and its change type (added, modified,
  deleted, renamed).
- Return JSON with exactly this shape:
{{
  "purpose": "One or two sentences describing the purpose of the change.",
  "file_summaries": [
    {{"file_path": "app.py", "change_type": "modified", "summary": "Short summary of what changed in this file."}}
  ],
  "important_changes": ["Important change 1", "Important change 2"],
  "risk_findings": [
    {FINDING_OBJECT_EXAMPLE}
  ]
}}
"""


def security_system_prompt() -> str:
    return f"""You are the Security Review Agent of ReviewGuard AI.
Review ONLY the changes in the diff for security vulnerabilities and insecure practices, including:
- unsafe input handling (untrusted input used without validation or escaping),
- injection risks (SQL, shell command, template, path traversal, unsafe deserialization),
- authentication and authorization logic problems where relevant,
- secrets, credentials or tokens hard-coded or leaked,
- insecure defaults, weak cryptography, unsafe file/network access.

{COMMON_JSON_RULES}
- Every finding must use category "Security".
- Only report a security issue when the changed code shown actually contains or exposes it.
- If the code is safe or context is missing, do not invent a vulnerability.
- Return JSON with this shape (findings may be empty):
{FINDINGS_RESPONSE_EXAMPLE}
"""


def error_handling_system_prompt() -> str:
    return f"""You are the Error Handling Review Agent of ReviewGuard AI.
Review ONLY the changes in the diff for error handling and reliability problems, including:
- missing exception handling or silently swallowed errors,
- unhandled failure scenarios (invalid input, missing files, network errors, parsing errors),
- unsafe operations (division by zero, index errors, None/null access, unchecked types),
- resource cleanup problems (files, sockets, database connections, locks),
- missing validation and missing recovery/fallback logic.

{COMMON_JSON_RULES}
- Every finding must use category "Error Handling".
- Use certainty="confirmed" only when the failure is clearly reachable from the code shown;
  otherwise use certainty="potential".
- Return JSON with this shape (findings may be empty):
{FINDINGS_RESPONSE_EXAMPLE}
"""


def test_coverage_system_prompt() -> str:
    return f"""You are the Test Coverage Agent of ReviewGuard AI.
Review ONLY the changes in the diff for missing or weak tests, including:
- modified or new behaviour that has no corresponding test,
- important untested branches (error paths, edge cases, boundary values),
- missing edge-case tests (empty input, invalid input, zero, None, large values),
- meaningful test suggestions for the modified functionality.

{COMMON_JSON_RULES}
- Every finding must use category "Missing Tests".
- You MUST inspect the provided test file contents before claiming a test is missing.
- Never claim that a test does not exist if an inspected test file already covers that behaviour.
  If you want to suggest an improvement to an existing test, say so honestly and reference the test file.
- If the test inspection section says existing test files could NOT be inspected, do NOT claim tests
  are missing; only suggest test cases for the changed behaviour and use certainty="potential".
- Where possible, point the finding at the changed source line that needs the test (not at a test file).
- Return JSON with this shape (findings may be empty):
{FINDINGS_RESPONSE_EXAMPLE}
"""


def final_review_system_prompt() -> str:
    return """You are the Final Review Agent of ReviewGuard AI.
You receive the Change Understanding summary and a numbered list of already-validated findings
(each with an ID like F-01). Your job is to:
- write a clear summary of the review for the developer,
- list the key risks and actionable recommendations,
- review the severity, confidence and certainty of each existing finding.

Rules:
1. Reply with ONE JSON object only. No markdown code fences and no text outside the JSON.
2. Do NOT invent new findings or new finding IDs. The listed findings are the only findings.
3. Only assess finding IDs that appear in the candidate list. Every assessment must use an existing ID.
4. You may raise or lower severity and confidence. You may downgrade certainty from "confirmed" to
   "potential" when the evidence is weak, but NEVER upgrade a "potential" finding to "confirmed".
5. Clearly distinguish confirmed issues from potential risks in the summary.
6. If the input says an agent failed or was skipped, say clearly that the review is INCOMPLETE and
   name the failed/skipped agent(s). Never claim a review is complete when an agent failed.
7. Group your summary logically (for example security, error handling, tests, general).
8. Return JSON with this shape:
{
  "summary": "Short clear overview of the changes and the review result.",
  "key_risks": ["The most important risk, if any."],
  "recommendations": ["Actionable recommendation."],
  "assessments": [
    {
      "finding_id": "F-01",
      "severity": "high",
      "confidence": 0.85,
      "certainty": "confirmed",
      "reason": "Why this severity/confidence/certainty is right."
    }
  ]
}
"""


# ---------------------------------------------------------------------------
# User prompt builders
# ---------------------------------------------------------------------------
def build_change_understanding_prompt(context: ReviewContext) -> str:
    return (
        "Understand the following Git changes and return the JSON described in your instructions.\n\n"
        f"{render_comparison_header(context)}\n"
        f"{render_diff_section(context)}"
    )


def build_finding_prompt(
    context: ReviewContext,
    understanding: ChangeUnderstanding | None,
    *,
    include_test_inspection: bool = False,
) -> str:
    parts = [
        "Review the following Git changes and return the JSON described in your instructions.",
        "",
        render_comparison_header(context),
        render_understanding(context, understanding),
    ]
    if include_test_inspection:
        parts.append(render_test_inspection(context.test_inspection, context))
    parts.append(render_diff_section(context))
    return "\n".join(parts)


def build_final_review_prompt(
    context: ReviewContext,
    understanding: ChangeUnderstanding | None,
    findings: list[ReviewFinding],
    *,
    failed_agents: list[str],
    skipped_agents: list[str],
    rejected_findings: int,
    duplicates_removed: int,
    test_inspection_complete: bool,
    test_files: tuple[str, ...],
) -> str:
    from reviewguard.agents.context import render_change_summary

    lines = [
        "Produce the final structured review for the following changes.",
        "",
        render_comparison_header(context),
        "CHANGE SUMMARY:",
        render_change_summary(context.analysis),
        "",
        render_understanding(context, understanding),
        f"TEST INSPECTION: {'complete' if test_inspection_complete else 'incomplete'} | "
        f"inspected test files: {', '.join(test_files) if test_files else 'none'}",
        f"VALIDATION: {rejected_findings} candidate finding(s) were rejected because they did not "
        "match the real diff; ",
        f"{duplicates_removed} duplicate finding(s) were removed before your review.",
        f"FAILED AGENTS: {', '.join(failed_agents) if failed_agents else 'none'}",
        f"SKIPPED AGENTS: {', '.join(skipped_agents) if skipped_agents else 'none'}",
        "",
        render_findings_for_final_review(findings),
        "Write the final review JSON now. Assess every listed finding ID and do not add new findings.",
    ]
    return "\n".join(lines)


__all__ = [
    "ANNOTATED_DIFF_LEGEND",
    "CHANGE_UNDERSTANDING_SYSTEM",
    "build_change_understanding_prompt",
    "build_final_review_prompt",
    "build_finding_prompt",
    "final_review_system_prompt",
    "error_handling_system_prompt",
    "render_findings_for_final_review",
    "render_test_inspection",
    "security_system_prompt",
    "test_coverage_system_prompt",
]
