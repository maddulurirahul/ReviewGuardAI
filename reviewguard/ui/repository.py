"""Streamlit page for inspecting Git repositories and comparing commits.

The page is organised like a short workflow:

  1. Choose a repository   - local Git folder or public GitHub URL
  2. Repository overview   - information, branches, recent commits
  3. Select two commits    - base (old) and target (new), with optional
                             manual references and a swap button
  4. Comparison result     - change summary, per-file table, diff viewer
                             with accurate base/target line numbers

All repository access happens through ``RepositorySource`` objects
(``LocalGitRepository`` / ``GitHubClient``), and all diff parsing happens in
``reviewguard.analysis.diff_analyzer``. This module only displays results.
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from datetime import datetime

import streamlit as st

from reviewguard.analysis.diff_analyzer import (
    LINE_ADDED,
    LINE_REMOVED,
    STATUS_ADDED,
    STATUS_DELETED,
    STATUS_MODIFIED,
    STATUS_RENAMED,
    DiffHunk,
    FileDiff,
)
from reviewguard.config import Settings
from reviewguard.integrations.git_manager import LocalGitRepository
from reviewguard.integrations.github_client import GitHubClient
from reviewguard.integrations.repository import (
    BranchInfo,
    CommitComparison,
    CommitInfo,
    RepositoryError,
    RepositoryInfo,
    RepositorySource,
    compare_commits,
)
from reviewguard.ui.review import render_review_panel

logger = logging.getLogger(__name__)

RECENT_COMMIT_LIMIT = 20

SOURCE_LOCAL = "Local Git repository"
SOURCE_GITHUB = "Public GitHub repository"

_STATE_LOADED = "repo_loaded"
_STATE_COMPARISON = "repo_comparison"
_STATE_BRANCH_ERROR = "repo_branch_error"

# Widget keys that hold selection state for the currently loaded repository.
# They are cleared whenever a different repository / branch is loaded.
_SELECTION_WIDGET_KEYS = (
    "repo_branch_select",
    "repo_base_select",
    "repo_target_select",
    "repo_base_manual",
    "repo_target_manual",
    "repo_file_filter",
)

_STATUS_LABELS = {
    STATUS_ADDED: "Added",
    STATUS_MODIFIED: "Modified",
    STATUS_DELETED: "Deleted",
    STATUS_RENAMED: "Renamed",
}
_STATUS_ICONS = {
    STATUS_ADDED: "🟢",
    STATUS_MODIFIED: "🟡",
    STATUS_DELETED: "🔴",
    STATUS_RENAMED: "🔵",
}
_FILTER_LABELS = {
    "All changes": None,
    "Added": STATUS_ADDED,
    "Modified": STATUS_MODIFIED,
    "Deleted": STATUS_DELETED,
    "Renamed": STATUS_RENAMED,
}

_CSS = """
<style>
.rg-diff {
    border: 1px solid #d7dde5;
    border-radius: 10px;
    overflow-x: auto;
    margin: 0.35rem 0 0.4rem 0;
    background: #ffffff;
}
.rg-diff table {
    width: 100%;
    border-collapse: collapse;
    font-family: "Cascadia Code", Consolas, "Courier New", monospace;
    font-size: 0.82rem;
    line-height: 1.5;
    margin: 0;
}
.rg-diff th {
    background: #f8fafc;
    color: #64748b;
    font-family: inherit;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.3rem 0.55rem;
    border: 0;
    border-bottom: 1px solid #e2e8f0;
}
.rg-diff th.rg-ln { text-align: right; }
.rg-diff th.rg-code-head { text-align: left; }
.rg-diff td {
    padding: 0 0.55rem;
    vertical-align: top;
    white-space: pre;
    border: 0;
}
.rg-diff td.rg-ln {
    width: 3.4rem;
    min-width: 3.4rem;
    text-align: right;
    color: #64748b;
    background: #f8fafc;
    user-select: none;
    border-right: 1px solid #e2e8f0;
}
.rg-diff td.rg-mark {
    width: 1.1rem;
    min-width: 1.1rem;
    text-align: center;
    padding-right: 0.2rem;
    color: #64748b;
    user-select: none;
}
.rg-diff tr.rg-add td.rg-code { background: #e6ffec; }
.rg-diff tr.rg-add td.rg-mark { background: #ccffd8; color: #116329; }
.rg-diff tr.rg-del td.rg-code { background: #ffebe9; }
.rg-diff tr.rg-del td.rg-mark { background: #ffd7d5; color: #82071e; }
.rg-diff td.rg-hunk {
    background: #f1f5f9;
    color: #475569;
    padding: 0.3rem 0.75rem;
    border-top: 1px solid #e2e8f0;
    border-bottom: 1px solid #e2e8f0;
    font-weight: 600;
}
</style>
"""


@dataclass
class LoadedRepository:
    """A repository whose basic information, branches and commits were loaded."""

    source: RepositorySource
    info: RepositoryInfo
    branches: list[BranchInfo]
    commits: list[CommitInfo]
    commits_branch: str | None

    def commit_by_sha(self, sha: str) -> CommitInfo | None:
        return next((commit for commit in self.commits if commit.sha == sha), None)


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|~])")


def _md(text: str) -> str:
    """Escape characters that Markdown would otherwise interpret."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", str(text))


def _code(text: str) -> str:
    """Format a value as inline code in Markdown."""
    return "`" + str(text).replace("`", "'") + "`"


def _format_date(iso_date: str) -> str:
    """Turn an ISO-8601 date string into a short, readable form."""
    if not iso_date:
        return "unknown date"
    try:
        parsed = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
    except ValueError:
        return iso_date
    return parsed.strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------
def _reset_state() -> None:
    """Forget the loaded repository, comparison and widget selections."""
    st.session_state.pop(_STATE_LOADED, None)
    st.session_state.pop(_STATE_COMPARISON, None)
    st.session_state.pop(_STATE_BRANCH_ERROR, None)
    for key in _SELECTION_WIDGET_KEYS:
        st.session_state.pop(key, None)


def _load_repository(factory) -> None:
    """Create the repository source, load its data and store it in session state."""
    try:
        with st.spinner("Loading repository information, branches and commits..."):
            source = factory()
            info = source.get_info()
            branches = source.list_branches()
            branch = info.default_branch or (branches[0].name if branches else None)
            commits = source.list_commits(limit=RECENT_COMMIT_LIMIT, branch=branch)
    except RepositoryError as exc:
        logger.warning("Could not load repository: %s", exc)
        _reset_state()
        st.error(f"Could not load repository: {exc}", icon="❌")
        return
    except Exception as exc:  # safety net: broken repositories must not crash the page
        logger.exception("Unexpected error while loading repository")
        _reset_state()
        st.error(f"Unexpected error while loading repository: {exc}", icon="❌")
        return

    logger.info(
        "Loaded repository '%s' (%s): %d branch(es), %d recent commit(s)",
        info.name,
        info.source,
        len(branches),
        len(commits),
    )
    _reset_state()
    st.session_state[_STATE_LOADED] = LoadedRepository(
        source=source, info=info, branches=branches, commits=commits, commits_branch=branch
    )
    st.rerun()


# ---------------------------------------------------------------------------
# Step 1: repository source form
# ---------------------------------------------------------------------------
def _render_source_form(settings: Settings) -> None:
    """Let the user load a local Git repository or a public GitHub repository."""
    with st.container(border=True):
        st.markdown("##### 1 · Choose a repository")
        source_kind = st.radio(
            "Repository source",
            options=(SOURCE_LOCAL, SOURCE_GITHUB),
            horizontal=True,
            key="repo_source",
        )

        if source_kind == SOURCE_LOCAL:
            col_input, col_button = st.columns([4, 1], vertical_alignment="bottom")
            with col_input:
                path = st.text_input(
                    "Local repository path",
                    placeholder=r"D:\Projects\my-repo",
                    key="repo_local_path",
                    help="A folder that contains a Git repository (the folder with the .git directory, or any folder inside it).",
                )
            with col_button:
                load_clicked = st.button("Load repository", key="repo_load_local_button", type="primary")
            if load_clicked:
                _load_repository(lambda: LocalGitRepository(path))
        else:
            col_input, col_button = st.columns([4, 1], vertical_alignment="bottom")
            with col_input:
                url = st.text_input(
                    "Public GitHub repository URL",
                    placeholder="https://github.com/owner/repo",
                    key="repo_github_url",
                    help="A public repository on github.com. No account or token is needed.",
                )
            with col_button:
                load_clicked = st.button("Load repository", key="repo_load_github_button", type="primary")
            if load_clicked:
                _load_repository(lambda: GitHubClient(url, token=settings.github_token or None))
            st.caption(
                "Public repositories work without a token. GitHub allows 60 unauthenticated requests per hour; "
                "an optional GITHUB_TOKEN in .env raises that limit to 5,000 per hour."
            )


# ---------------------------------------------------------------------------
# Step 2: repository information, branches and commits
# ---------------------------------------------------------------------------
def _render_overview(loaded: LoadedRepository) -> None:
    """Show repository information, branches and the recent commits table."""
    info = loaded.info
    with st.container(border=True):
        st.markdown("##### Repository information")
        columns = st.columns(4)
        fields = (
            ("Name", _code(info.name)),
            ("Source", "Local Git repository" if info.source == "local" else "GitHub (public)"),
            ("Default branch", _code(info.default_branch) if info.default_branch else "_detached HEAD_"),
            ("Location", _code(info.location)),
        )
        for column, (label, value) in zip(columns, fields):
            column.caption(label)
            column.markdown(value)

        if info.description:
            st.markdown(_md(info.description))
        extras: list[str] = []
        if info.stars is not None:
            extras.append(f"⭐ {info.stars:,} stars on GitHub")
        extras.append(f"{len(loaded.branches)} branch(es) available")
        extras.append(f"showing the {len(loaded.commits)} most recent commit(s) from {_code(loaded.commits_branch or 'HEAD')}")
        st.caption(" · ".join(extras))
        if info.web_url:
            st.markdown(f"[Open this repository on GitHub]({info.web_url})")

    left, right = st.columns([2, 3], gap="medium")

    with left:
        with st.container(border=True):
            st.markdown("##### Branches")
            if loaded.branches:
                for branch in loaded.branches:
                    sha = _code(branch.commit_sha[:7]) if branch.commit_sha else "_no commits yet_"
                    marker = "  ⭐ **default**" if branch.is_default else ""
                    st.markdown(f"- {_code(branch.name)} · {sha}{marker}")
                st.caption("⭐ = the currently checked-out branch (shown first).")
            elif info.source == "local":
                st.info("This repository has no branches yet because it has no commits.")
            else:
                st.info("No branches were reported for this repository.")

    with right:
        with st.container(border=True):
            st.markdown("##### Recent commits")
            branch_names = [branch.name for branch in loaded.branches]
            if branch_names:
                default_index = next((i for i, b in enumerate(loaded.branches) if b.is_default), 0)
                current_index = next(
                    (i for i, name in enumerate(branch_names) if name == loaded.commits_branch), default_index
                )
                st.selectbox(
                    "Show commits from branch",
                    options=branch_names,
                    index=current_index,
                    key="repo_branch_select",
                    on_change=_on_branch_changed,
                    args=(loaded,),
                )
            branch_error = st.session_state.pop(_STATE_BRANCH_ERROR, None)
            if branch_error:
                st.error(branch_error, icon="⚠️")

            if loaded.commits:
                rows = [
                    {
                        "Commit": commit.short_sha,
                        "Title": commit.title,
                        "Author": commit.author,
                        "Date": _format_date(commit.date),
                    }
                    for commit in loaded.commits
                ]
                st.dataframe(rows, hide_index=True)
                st.caption(
                    f"Showing up to {RECENT_COMMIT_LIMIT} commits, newest first. "
                    "The full commit SHA, author and date are used for the comparison."
                )
            else:
                st.info("No commits found. A repository needs at least one commit before commits can be compared.")


def _on_branch_changed(loaded: LoadedRepository) -> None:
    """Load the commits of the branch the user just picked."""
    selected = st.session_state.get("repo_branch_select")
    if not selected or selected == loaded.commits_branch:
        return
    try:
        commits = loaded.source.list_commits(limit=RECENT_COMMIT_LIMIT, branch=selected)
    except RepositoryError as exc:
        logger.warning("Could not load commits for branch '%s': %s", selected, exc)
        # Put the selectbox back where it was and remember the error for display.
        st.session_state["repo_branch_select"] = loaded.commits_branch
        st.session_state[_STATE_BRANCH_ERROR] = f"Could not load commits for branch '{selected}': {exc}"
        return

    loaded.commits = commits
    loaded.commits_branch = selected
    st.session_state[_STATE_COMPARISON] = None
    for key in ("repo_base_select", "repo_target_select", "repo_base_manual", "repo_target_manual", "repo_file_filter"):
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# Step 3: commit selection
# ---------------------------------------------------------------------------
def _swap_commits() -> None:
    """Widget callback: exchange the base and target selection."""
    base = st.session_state.get("repo_base_select")
    target = st.session_state.get("repo_target_select")
    if base is not None and target is not None:
        st.session_state["repo_base_select"], st.session_state["repo_target_select"] = target, base


def _run_comparison(loaded: LoadedRepository, base_ref: str, target_ref: str) -> None:
    """Compare two references and store the result in session state."""
    try:
        with st.spinner("Comparing commits..."):
            comparison = compare_commits(loaded.source, base_ref, target_ref)
    except RepositoryError as exc:
        logger.warning("Commit comparison failed (%s -> %s): %s", base_ref, target_ref, exc)
        st.session_state[_STATE_COMPARISON] = None
        st.error(f"Could not compare commits: {exc}", icon="❌")
        return
    except Exception as exc:  # safety net
        logger.exception("Unexpected error while comparing commits")
        st.session_state[_STATE_COMPARISON] = None
        st.error(f"Unexpected error while comparing commits: {exc}", icon="❌")
        return

    st.session_state[_STATE_COMPARISON] = comparison


def _render_commit_selection(loaded: LoadedRepository) -> None:
    """Base/target commit pickers, manual references and the compare button."""
    with st.container(border=True):
        st.markdown("##### 2 · Select two commits to compare")

        commits = loaded.commits
        if not commits:
            st.info("There are no commits to compare yet.")
            return

        shas = [commit.sha for commit in commits]
        by_sha = {commit.sha: commit for commit in commits}
        default_base = shas[1] if len(shas) > 1 else shas[0]
        default_target = shas[0]
        if st.session_state.get("repo_base_select") not in shas:
            st.session_state["repo_base_select"] = default_base
        if st.session_state.get("repo_target_select") not in shas:
            st.session_state["repo_target_select"] = default_target

        def option_label(sha: str) -> str:
            commit = by_sha[sha]
            return f"{commit.short_sha} · {commit.title} · {commit.author} · {_format_date(commit.date)}"

        col_base, col_swap, col_target = st.columns([5, 1, 5], vertical_alignment="bottom")
        with col_base:
            base_choice = st.selectbox("Base commit (old)", options=shas, format_func=option_label, key="repo_base_select")
        with col_swap:
            st.button("⇄ Swap", key="repo_swap_button", on_click=_swap_commits, help="Swap base and target")
        with col_target:
            target_choice = st.selectbox(
                "Target commit (new)", options=shas, format_func=option_label, key="repo_target_select"
            )

        with st.expander("Advanced: enter commit references manually (SHA, branch or tag)"):
            st.caption(
                "A reference typed here replaces the selection above for that side. "
                "Both references are validated before anything is compared."
            )
            col_manual_base, col_manual_target = st.columns(2)
            manual_base = col_manual_base.text_input(
                "Base reference (manual)", key="repo_base_manual", placeholder="e.g. a1b2c3d, main, v1.0"
            )
            manual_target = col_manual_target.text_input(
                "Target reference (manual)", key="repo_target_manual", placeholder="e.g. a1b2c3d, main, v1.0"
            )

        compare_clicked = st.button("Compare commits", key="repo_compare_button", type="primary")
        st.caption(
            "Changes are measured from base → target: a '+' line exists only in the target, "
            "a '−' line exists only in the base."
        )
        if compare_clicked:
            base_ref = (manual_base or "").strip() or base_choice
            target_ref = (manual_target or "").strip() or target_choice
            _run_comparison(loaded, base_ref, target_ref)


# ---------------------------------------------------------------------------
# Step 4: comparison result and diff viewer
# ---------------------------------------------------------------------------
def _format_hunk_header(hunk: DiffHunk) -> str:
    """Recreate the ``@@ -a,b +c,d @@`` line of a hunk."""
    header = f"@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@"
    if hunk.section_header:
        header += f" {hunk.section_header}"
    return header


def _diff_table_html(file_diff: FileDiff) -> str:
    """Build a GitHub-style HTML table for all hunks of one file.

    The left number column is the line number in the base version of the file,
    the right column is the line number in the target version. Added lines
    only have a target number; removed lines only have a base number.
    """
    parts: list[str] = [
        '<div class="rg-diff"><table><thead><tr>',
        '<th class="rg-ln">Base</th><th class="rg-ln">Target</th><th class="rg-mark"></th>',
        '<th class="rg-code-head">Code</th>',
        "</tr></thead><tbody>",
    ]
    for hunk in file_diff.hunks:
        parts.append(
            f'<tr><td class="rg-hunk" colspan="4">{html.escape(_format_hunk_header(hunk))}</td></tr>'
        )
        for line in hunk.lines:
            if line.kind == LINE_ADDED:
                row_class, marker = "rg-add", "+"
            elif line.kind == LINE_REMOVED:
                row_class, marker = "rg-del", "-"
            else:
                row_class, marker = "rg-ctx", " "
            old_number = "" if line.old_line is None else str(line.old_line)
            new_number = "" if line.new_line is None else str(line.new_line)
            content = html.escape(line.content) if line.content else " "
            parts.append(
                f'<tr class="{row_class}">'
                f'<td class="rg-ln">{old_number}</td>'
                f'<td class="rg-ln">{new_number}</td>'
                f'<td class="rg-mark">{marker}</td>'
                f'<td class="rg-code">{content}</td></tr>'
            )
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _file_heading(file_diff: FileDiff) -> str:
    """One-line title for a file expander."""
    icon = _STATUS_ICONS.get(file_diff.status, "⚪")
    label = _STATUS_LABELS.get(file_diff.status, file_diff.status.title())
    if file_diff.status == STATUS_RENAMED:
        name = f"{file_diff.old_path} → {file_diff.new_path}"
    else:
        name = file_diff.path
    return f"{icon} {label} · {name} · +{file_diff.added_lines} −{file_diff.removed_lines}"


def _render_commit_card(column, heading: str, commit: CommitInfo) -> None:
    with column:
        with st.container(border=True):
            st.caption(heading)
            st.markdown(f"{_code(commit.short_sha)} {_md(commit.title)}")
            st.caption(f"{commit.author} · {_format_date(commit.date)}")


def _render_comparison(comparison: CommitComparison) -> None:
    """Show the summary metrics, changed files table and diff viewer."""
    analysis = comparison.analysis
    st.markdown("### Comparison result")

    base_col, arrow_col, target_col = st.columns([5, 1, 5], vertical_alignment="center")
    _render_commit_card(base_col, "BASE · old commit", comparison.base)
    with arrow_col:
        st.markdown("<div style='text-align:center;font-size:1.7rem;color:#64748b;'>→</div>", unsafe_allow_html=True)
    _render_commit_card(target_col, "TARGET · new commit", comparison.target)

    metrics = st.columns(5)
    metrics[0].metric("Files changed", len(analysis.files))
    metrics[1].metric("Added lines", f"+{analysis.total_added_lines}")
    metrics[2].metric("Deleted lines", f"-{analysis.total_removed_lines}")
    metrics[3].metric("Changed sections", analysis.total_changed_sections)
    metrics[4].metric("Renamed files", len(analysis.renamed_files))

    if analysis.is_empty:
        st.info("No differences found between the selected commits.")
        return

    st.markdown("#### Changed files")
    rows = []
    for file_diff in analysis.files:
        if file_diff.status == STATUS_RENAMED:
            shown_path = f"{file_diff.old_path} → {file_diff.new_path}"
        else:
            shown_path = file_diff.path
        if file_diff.has_line_details:
            line_diff = "available"
        elif file_diff.is_binary:
            line_diff = "binary file"
        else:
            line_diff = "not available"
        rows.append(
            {
                "Status": _STATUS_LABELS.get(file_diff.status, file_diff.status.title()),
                "File": shown_path,
                "Added": file_diff.added_lines,
                "Deleted": file_diff.removed_lines,
                "Sections": len(file_diff.changed_sections),
                "Line diff": line_diff,
            }
        )
    st.dataframe(rows, hide_index=True)

    if analysis.renamed_files:
        st.caption(
            f"{len(analysis.renamed_files)} file(s) were detected as renamed: "
            + ", ".join(f"{f.old_path} → {f.new_path}" for f in analysis.renamed_files)
        )
    if analysis.files_without_line_details:
        st.caption(
            "Files without line-by-line differences: "
            + ", ".join(f.path for f in analysis.files_without_line_details)
            + ". These are binary files, mode-only changes, or diffs omitted by the GitHub API (too large)."
        )

    st.markdown("#### Diff viewer")
    st.caption(
        "Each row shows the line number in the base file (left), the line number in the target file, "
        "and the code. Green rows were added in the target; red rows were removed from the base; "
        "unchanged lines around a change are shown in normal text."
    )
    chosen_filter = st.selectbox("Show", options=list(_FILTER_LABELS), key="repo_file_filter")
    wanted_status = _FILTER_LABELS[chosen_filter]
    visible_files = [f for f in analysis.files if wanted_status is None or f.status == wanted_status]

    if not visible_files:
        st.info(f"No '{chosen_filter.lower()}' files in this comparison.")
    for file_diff in visible_files:
        with st.expander(_file_heading(file_diff), expanded=len(visible_files) <= 3):
            if file_diff.status == STATUS_RENAMED:
                st.caption(f"Renamed from `{file_diff.old_path}` to `{file_diff.new_path}`.")
            if file_diff.hunks:
                st.html(_diff_table_html(file_diff))
                st.caption(
                    f"{len(file_diff.hunks)} hunk(s) · {len(file_diff.changed_sections)} changed section(s) · "
                    f"+{file_diff.added_lines} added / -{file_diff.removed_lines} deleted line(s)"
                )
            elif file_diff.is_binary:
                st.info("Binary file - no text diff is available for this file.")
            else:
                st.info(
                    "No line-by-line diff is available for this file. It may be a mode-only change, "
                    "or GitHub omitted the patch because the change is too large."
                )

    st.download_button(
        "Download raw unified diff",
        data=comparison.raw_diff or "",
        file_name=f"reviewguard-{comparison.base.short_sha}-to-{comparison.target.short_sha}.diff",
        mime="text/plain",
        key="repo_download_diff",
        disabled=not comparison.raw_diff,
    )


# ---------------------------------------------------------------------------
# Page entry point
# ---------------------------------------------------------------------------
def render_repository_page(settings: Settings) -> None:
    """Render the complete Repository page."""
    st.html(_CSS)
    st.markdown("## 📁 Repository")
    st.caption(
        "Inspect a local Git repository or a public GitHub repository: browse its branches and recent commits, "
        "compare any two commits and see exactly which lines were added, removed or moved."
    )

    _render_source_form(settings)

    loaded: LoadedRepository | None = st.session_state.get(_STATE_LOADED)
    if loaded is None:
        st.info("Load a repository above to see its branches, recent commits and commit comparison tools.")
        return

    _render_overview(loaded)
    _render_commit_selection(loaded)

    comparison: CommitComparison | None = st.session_state.get(_STATE_COMPARISON)
    if comparison is not None:
        st.divider()
        _render_comparison(comparison)
        st.divider()
        render_review_panel(comparison, loaded.source, settings)
