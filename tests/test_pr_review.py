"""Phase 8 tests: GitHub PR retrieval, private-repo errors, review previews and
the explicit confirmation gate for publishing.

Every HTTP interaction uses fake sessions; every LLM is scripted. No request is
sent to GitHub and no review is posted anywhere.
"""

from __future__ import annotations

import base64
import copy
import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import requests

from reviewguard.agents.schemas import (
    Certainty,
    FinalReview,
    ReviewFinding,
    ReviewStatus,
    Severity,
)
from reviewguard.analysis.diff_analyzer import analyze_diff
from reviewguard.integrations.github_client import (
    GitHubApiError,
    GitHubClient,
    GitHubConfirmationError,
    GitHubError,
    GitHubNetworkError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    InvalidPullRequestError,
    PullRequestInfo,
    github_files_to_unified_diff,
    redact_secrets,
)
from reviewguard.integrations.repository import (
    CommitComparison,
    CommitInfo,
    RepositoryError,
)
from reviewguard.pr_review import (
    GITHUB_PR_REVIEW_LABEL,
    GITHUB_PR_REVIEW_TYPE,
    PullRequestReviewPreview,
    PullRequestReviewResult,
    build_inline_comment_body,
    build_pr_review_preview,
    map_finding_to_inline_comment,
    publish_pr_review,
    run_pull_request_review,
)
from reviewguard.reporting import (
    build_report,
    parse_json_report,
    render_html,
    render_json,
    render_markdown,
    report_formats,
)
from reviewguard.storage import Database, ReviewRepository
from tests.agent_test_helpers import (
    ScriptedStructuredLLM,
    final_response,
    finding_dict,
    findings_response,
    understanding_response,
)
from tests.test_agent_pipeline import AGENT_NAMES
from tests.test_storage import make_settings

REPO_API = "https://api.github.com/repos/octocat/Hello-World"
TOKEN = "ghp_PRIVATE_REPO_SECRET_TOKEN_123"
BASE_SHA = "1" * 40
HEAD_SHA = "2" * 40
PR_URL = "https://github.com/octocat/Hello-World/pull/7"

PR_JSON = {
    "number": 7,
    "title": "Add shell runner",
    "state": "open",
    "html_url": PR_URL,
    "user": {"login": "alice"},
    "base": {"ref": "main", "sha": BASE_SHA, "label": "octocat:main"},
    "head": {"ref": "feature/runner", "sha": HEAD_SHA, "label": "alice:feature/runner"},
    "draft": False,
    "merged": False,
    "created_at": "2026-01-01T10:00:00Z",
    "updated_at": "2026-01-02T10:00:00Z",
    "changed_files": 1,
    "additions": 2,
    "deletions": 1,
    "body": "Pulls in a shell helper.",
}

PR_PATCH = "@@ -1,2 +1,3 @@\n import os\n-x = 1\n+def run(cmd):\n+    return os.system(cmd)\n"

PR_FILES = [
    {
        "filename": "app.py",
        "status": "modified",
        "additions": 2,
        "deletions": 1,
        "patch": PR_PATCH,
    }
]


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, payload, status_code: int = 200, headers: dict | None = None, links: dict | None = None) -> None:
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self.links = links or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Records GET and POST requests and serves queued fake responses."""

    def __init__(self, gets=(), posts=()) -> None:
        self.get_responses = list(gets)
        self.post_responses = list(posts)
        self.calls: list[dict] = []
        self.get_count = 0
        self.post_count = 0

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(
            {"method": "GET", "url": url, "params": params, "headers": headers, "timeout": timeout}
        )
        item = self.get_responses[min(self.get_count, len(self.get_responses) - 1)]
        self.get_count += 1
        if isinstance(item, Exception):
            raise item
        return item

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append(
            {"method": "POST", "url": url, "json": json, "headers": headers, "timeout": timeout}
        )
        item = self.post_responses[min(self.post_count, len(self.post_responses) - 1)]
        self.post_count += 1
        if isinstance(item, Exception):
            raise item
        return item

    @property
    def post_calls(self) -> list[dict]:
        return [call for call in self.calls if call["method"] == "POST"]


def make_client(gets=(), posts=(), *, token: str | None = None, timeout: float = 5.0):
    session = FakeSession(gets, posts)
    client = GitHubClient(
        "https://github.com/octocat/Hello-World",
        token=token,
        timeout=timeout,
        session=session,
    )
    return client, session


def pr_info(**overrides) -> PullRequestInfo:
    data = {
        "number": 7,
        "title": "Add shell runner",
        "state": "open",
        "html_url": PR_URL,
        "author": "alice",
        "base_ref": "main",
        "base_sha": BASE_SHA,
        "head_ref": "feature/runner",
        "head_sha": HEAD_SHA,
        "base_label": "octocat:main",
        "head_label": "alice:feature/runner",
    }
    data.update(overrides)
    return PullRequestInfo(**data)


def pr_comparison(files: list[dict] | None = None) -> CommitComparison:
    raw_diff = github_files_to_unified_diff(PR_FILES if files is None else files)
    base = CommitInfo(
        sha=BASE_SHA,
        title="PR base: main",
        author="octocat",
        date="2026-01-01T10:00:00Z",
        message="Base of pull request #7",
    )
    target = CommitInfo(
        sha=HEAD_SHA,
        title="Add shell runner",
        author="alice",
        date="2026-01-02T10:00:00Z",
        message="Add shell runner (#7)",
        web_url=PR_URL,
    )
    return CommitComparison(base=base, target=target, raw_diff=raw_diff, analysis=analyze_diff(raw_diff))


def pr_llm(*, security=None, error=None, tests=None):
    default_security = finding_dict(
        title="User input reaches os.system",
        description="The new helper passes cmd straight to the shell.",
        file_path="app.py",
        side="target",
        line=3,
        category="Security",
        severity="high",
        confidence=0.9,
        certainty="confirmed",
        code_evidence="return os.system(cmd)",
        recommended_fix="Use subprocess.run with a list of arguments and shell=False.",
    )
    return ScriptedStructuredLLM(
        [
            understanding_response(
                purpose="Add a shell helper that reads a command.",
                file_summaries=[
                    {"file_path": "app.py", "change_type": "modified", "summary": "Adds run(cmd)."}
                ],
                important_changes=["run(cmd) runs os.system with its argument"],
            ),
            findings_response(*([default_security] if security is None else security)),
            findings_response(*(error or [])),
            findings_response(*(tests or [])),
            final_response(
                summary="The pull request adds a shell helper that passes input to os.system.",
                key_risks=["User input reaches os.system"],
                recommendations=["Use subprocess.run with shell=False"],
                assessments=[],
            ),
        ]
    )


def direct_finding(
    fid: str,
    *,
    file_path: str = "app.py",
    line: int = 3,
    side: str = "target",
    title: str = "Finding title",
    evidence: str = "return os.system(cmd)",
) -> ReviewFinding:
    return ReviewFinding(
        id=fid,
        category="Security",
        title=title,
        description="Detailed description of the finding.",
        file_path=file_path,
        line=line,
        side=side,
        base_line=line if side == "base" else None,
        target_line=line if side == "target" else None,
        severity=Severity.HIGH,
        confidence=0.9,
        certainty=Certainty.CONFIRMED,
        code_evidence=evidence,
        recommended_fix="Use subprocess.run with shell=False.",
        source_agent="security-review",
    )


def direct_review(findings=None, **overrides) -> FinalReview:
    data = {
        "summary": "The pull request adds a shell helper.",
        "findings": findings or [],
        "complete": True,
        "empty_diff": False,
        "model": "fake-model",
        "review_status": ReviewStatus.COMPLETE,
    }
    data.update(overrides)
    return FinalReview(**data)


# ---------------------------------------------------------------------------
# Pull request retrieval
# ---------------------------------------------------------------------------
class PullRequestRetrievalTests(unittest.TestCase):
    def test_get_pull_request_maps_metadata_without_token(self) -> None:
        client, session = make_client([FakeResponse(PR_JSON)])
        pr = client.get_pull_request(7)

        self.assertEqual(pr.number, 7)
        self.assertEqual(pr.title, "Add shell runner")
        self.assertEqual(pr.state, "open")
        self.assertEqual(pr.html_url, PR_URL)
        self.assertEqual(pr.author, "alice")
        self.assertEqual(pr.base_ref, "main")
        self.assertEqual(pr.base_sha, BASE_SHA)
        self.assertEqual(pr.head_ref, "feature/runner")
        self.assertEqual(pr.head_sha, HEAD_SHA)
        self.assertFalse(pr.draft)
        self.assertFalse(pr.merged)
        self.assertEqual(pr.changed_files, 1)
        self.assertEqual(pr.additions, 2)
        self.assertEqual(pr.deletions, 1)
        self.assertEqual(pr.body, "Pulls in a shell helper.")
        self.assertEqual(pr.label, "PR #7: Add shell runner")
        self.assertEqual(session.calls[0]["url"], f"{REPO_API}/pulls/7")
        self.assertNotIn("Authorization", session.calls[0]["headers"])

    def test_get_pull_request_uses_bearer_token_and_never_exposes_it(self) -> None:
        client, session = make_client([FakeResponse(PR_JSON)], token=TOKEN)

        pr = client.get_pull_request(7)

        self.assertEqual(pr.number, 7)
        self.assertEqual(session.calls[0]["headers"]["Authorization"], f"Bearer {TOKEN}")
        self.assertNotIn(TOKEN, repr(client))
        self.assertIn("authenticated=True", repr(client))
        self.assertIn("octocat/Hello-World", repr(client))

    def test_pull_request_without_html_url_or_shas_is_handled(self) -> None:
        payload = copy.deepcopy(PR_JSON)
        payload.pop("html_url")
        client, _ = make_client([FakeResponse(payload)])
        pr = client.get_pull_request(7)
        self.assertEqual(pr.html_url, "https://github.com/octocat/Hello-World/pull/7")

        broken = copy.deepcopy(PR_JSON)
        broken["head"] = {}
        client, _ = make_client([FakeResponse(broken)])
        with self.assertRaises(GitHubError) as ctx:
            client.get_pull_request(7)
        self.assertIn("base/head commit", str(ctx.exception))

    def test_string_pr_number_is_accepted(self) -> None:
        client, session = make_client([FakeResponse(PR_JSON)])
        pr = client.get_pull_request(" 7 ")
        self.assertEqual(pr.number, 7)
        self.assertEqual(session.calls[0]["url"], f"{REPO_API}/pulls/7")

    def test_invalid_pr_numbers_fail_before_any_request(self) -> None:
        client, session = make_client([FakeResponse(PR_JSON)])
        for number in (0, -1, "abc", "", None, True, "+5", "1.5"):
            with self.subTest(number=number):
                with self.assertRaises(InvalidPullRequestError):
                    client.get_pull_request(number)
                with self.assertRaises(InvalidPullRequestError):
                    client.list_pull_request_files(number)
        self.assertEqual(session.calls, [])

    def test_list_pull_request_files_follows_pagination(self) -> None:
        next_url = f"{REPO_API}/pulls/7/files?per_page=100&page=2"
        page_one = FakeResponse(
            [{"filename": "a.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b\n"}],
            links={"next": {"url": next_url}},
        )
        page_two = FakeResponse(
            [{"filename": "b.py", "status": "added", "patch": "@@ -0,0 +1 @@\n+print(1)\n"}]
        )
        client, session = make_client([page_one, page_two])

        files = client.list_pull_request_files(7)

        self.assertEqual([entry["filename"] for entry in files], ["a.py", "b.py"])
        self.assertEqual(session.calls[0]["url"], f"{REPO_API}/pulls/7/files")
        self.assertEqual(session.calls[0]["params"], {"per_page": 100})
        self.assertEqual(session.calls[1]["url"], next_url)
        self.assertIsNone(session.calls[1]["params"])

    def test_list_pull_request_files_filters_non_file_entries(self) -> None:
        client, _ = make_client(
            [FakeResponse([{"filename": "ok.py", "status": "modified"}, {"status": "modified"}, "junk", None])]
        )
        files = client.list_pull_request_files(7)
        self.assertEqual([entry["filename"] for entry in files], ["ok.py"])

    def test_pull_request_comparison_builds_standard_diff(self) -> None:
        client, session = make_client([FakeResponse(PR_JSON), FakeResponse(PR_FILES)])

        pr, comparison = client.pull_request_comparison(7)

        self.assertEqual(pr.number, 7)
        self.assertEqual([call["method"] for call in session.calls], ["GET", "GET"])
        self.assertEqual(session.calls[1]["url"], f"{REPO_API}/pulls/7/files")
        self.assertEqual(comparison.base.sha, BASE_SHA)
        self.assertEqual(comparison.target.sha, HEAD_SHA)
        self.assertEqual(comparison.target.title, "Add shell runner")
        self.assertEqual(comparison.target.author, "alice")
        self.assertEqual(comparison.target.web_url, PR_URL)
        self.assertEqual(len(comparison.analysis.files), 1)
        file_diff = comparison.analysis.files[0]
        self.assertEqual(file_diff.path, "app.py")
        self.assertEqual(file_diff.status, "modified")
        self.assertEqual(
            [line.new_line for line in file_diff.hunks[0].lines if line.new_line is not None],
            [1, 2, 3],
        )
        removed = [line for line in file_diff.hunks[0].lines if line.kind == "removed"]
        self.assertEqual([(line.old_line, line.content) for line in removed], [(2, "x = 1")])
        self.assertEqual(comparison.analysis.total_added_lines, 2)
        self.assertEqual(comparison.analysis.total_removed_lines, 1)

    def test_files_without_patch_are_preserved_without_invented_lines(self) -> None:
        binary_files = [
            {"filename": "logo.png", "status": "modified", "additions": 0, "deletions": 0},
        ]
        client, _ = make_client([FakeResponse(binary_files)])
        diff_text = client.get_pull_request_diff(7)
        self.assertIn("diff --git a/logo.png b/logo.png", diff_text)
        self.assertNotIn("@@", diff_text)
        analysis = analyze_diff(diff_text)
        self.assertEqual([f.path for f in analysis.files_without_line_details], ["logo.png"])

    def test_diff_can_be_reused_from_preloaded_metadata(self) -> None:
        client, session = make_client([])
        pr = pr_info()
        returned_pr, comparison = client.pull_request_comparison(7, pull_request=pr, files=PR_FILES)
        self.assertEqual(returned_pr, pr)
        self.assertEqual(session.calls, [])
        self.assertEqual(comparison.target.title, "Add shell runner")
        self.assertEqual(comparison.analysis.files[0].path, "app.py")


# ---------------------------------------------------------------------------
# Private repository authentication and error clarity
# ---------------------------------------------------------------------------
class PrivateRepositoryAuthTests(unittest.TestCase):
    def test_401_without_token_explains_private_repositories(self) -> None:
        client, _ = make_client([FakeResponse({"message": "Requires authentication"}, status_code=401)])
        with self.assertRaises(GitHubApiError) as ctx:
            client.get_info()
        self.assertEqual(ctx.exception.status_code, 401)
        message = str(ctx.exception)
        self.assertIn("HTTP 401", message)
        self.assertIn("A GITHUB_TOKEN is required to access private repositories", message)
        self.assertIn("public repositories work without a token", message)

    def test_401_with_token_explains_invalid_or_expired_token_without_echoing_it(self) -> None:
        client, _ = make_client(
            [FakeResponse({"message": "Bad credentials"}, status_code=401)], token=TOKEN
        )
        with self.assertRaises(GitHubApiError) as ctx:
            client.get_pull_request(7)
        message = str(ctx.exception)
        self.assertIn("HTTP 401", message)
        self.assertIn("GITHUB_TOKEN is invalid or has expired", message)
        self.assertIn("'repo' scope", message)
        self.assertIn("Bad credentials", message)
        self.assertNotIn(TOKEN, message)
        self.assertNotIn("ghp_", message)

    def test_403_with_token_explains_missing_permissions_without_echoing_it(self) -> None:
        response = FakeResponse(
            {"message": "Resource not accessible by personal access token"},
            status_code=403,
            headers={"X-RateLimit-Remaining": "12"},
        )
        client, _ = make_client([response], token=TOKEN)
        with self.assertRaises(GitHubApiError) as ctx:
            client.get_info()
        self.assertEqual(ctx.exception.status_code, 403)
        message = str(ctx.exception)
        self.assertIn("HTTP 403", message)
        self.assertIn("GITHUB_TOKEN may be missing the permissions/scope", message)
        self.assertIn("private repositories need 'repo' access", message)
        self.assertNotIn(TOKEN, message)

    def test_403_without_token_mentions_private_repository_and_token(self) -> None:
        response = FakeResponse({"message": "Forbidden"}, status_code=403, headers={"X-RateLimit-Remaining": "12"})
        client, _ = make_client([response])
        with self.assertRaises(GitHubApiError) as ctx:
            client.get_info()
        message = str(ctx.exception)
        self.assertIn("This repository may be private", message)
        self.assertIn("GITHUB_TOKEN in .env with 'repo' access", message)

    def test_404_without_token_mentions_private_repositories(self) -> None:
        for fetch in (lambda c: c.get_info(), lambda c: c.get_pull_request(7)):
            with self.subTest(fetch=fetch):
                client, _ = make_client([FakeResponse({"message": "Not Found"}, status_code=404)])
                with self.assertRaises(GitHubNotFoundError) as ctx:
                    fetch(client)
                message = str(ctx.exception)
                self.assertIn("not found", message)
                self.assertIn("public", message.lower())
                self.assertIn("Private repositories require a GITHUB_TOKEN", message)

    def test_404_with_token_suggests_checking_token_access(self) -> None:
        client, _ = make_client(
            [FakeResponse({"message": "Not Found"}, status_code=404)], token=TOKEN
        )
        with self.assertRaises(GitHubNotFoundError) as ctx:
            client.get_pull_request(7)
        message = str(ctx.exception)
        self.assertIn("Pull request #7 was not found", message)
        self.assertIn("octocat/Hello-World", message)
        self.assertIn("GITHUB_TOKEN is valid, has not expired", message)
        self.assertIn("'repo' access", message)
        self.assertNotIn(TOKEN, message)

    def test_rate_limit_is_reported_without_leaking_token(self) -> None:
        response = FakeResponse(
            {"message": "API rate limit exceeded"},
            status_code=403,
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "0"},
        )
        client, _ = make_client([response], token=TOKEN)
        with self.assertRaises(GitHubRateLimitError) as ctx:
            client.get_pull_request(7)
        self.assertIn("GITHUB_TOKEN's request limit", str(ctx.exception))
        self.assertNotIn(TOKEN, str(ctx.exception))
        self.assertIsInstance(ctx.exception, RepositoryError)

    def test_secondary_rate_limit_on_files_listing(self) -> None:
        response = FakeResponse({}, status_code=429, headers={"Retry-After": "30"})
        client, _ = make_client([response], token=TOKEN)
        with self.assertRaises(GitHubRateLimitError) as ctx:
            client.list_pull_request_files(7)
        message = str(ctx.exception)
        self.assertIn("rate limit exceeded", message)
        self.assertIn("GITHUB_TOKEN's request limit", message)
        self.assertNotIn(TOKEN, message)

    def test_server_error_body_and_network_errors_redact_token(self) -> None:
        response = FakeResponse({"message": f"bad header Bearer {TOKEN}"}, status_code=500)
        client, _ = make_client([response], token=TOKEN)
        with self.assertRaises(GitHubApiError) as ctx:
            client.get_info()
        message = str(ctx.exception)
        self.assertNotIn(TOKEN, message)
        self.assertIn("[REDACTED]", message)

        network = requests.exceptions.TooManyRedirects(f"redirect loop with {TOKEN}")
        client, _ = make_client([network], token=TOKEN)
        with self.assertRaises(GitHubNetworkError) as ctx:
            client.get_info()
        self.assertNotIn(TOKEN, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_logs_never_contain_token(self) -> None:
        client, _ = make_client(
            [FakeResponse(PR_JSON), FakeResponse({"message": f"nope {TOKEN}"}, status_code=403, headers={"X-RateLimit-Remaining": "9"})],
            token=TOKEN,
        )
        with self.assertLogs("reviewguard", level="DEBUG") as logs:
            logging.getLogger("reviewguard.integrations.github_client").info("Client %r", client)
            client.get_pull_request(7)
            try:
                client.get_pull_request(7)
            except GitHubApiError as exc:
                logging.getLogger("reviewguard.integrations.github_client").warning("Error: %s", exc)
        joined = "\n".join(logs.output)
        self.assertNotIn(TOKEN, joined)
        self.assertNotIn("ghp_", joined)

    def test_redact_secrets_helper(self) -> None:
        self.assertEqual(redact_secrets(f"a {TOKEN} b", TOKEN), "a [REDACTED] b")
        self.assertEqual(redact_secrets("plain", None, ""), "plain")
        self.assertEqual(redact_secrets(None, TOKEN), "")


# ---------------------------------------------------------------------------
# Review preview building and safe inline mapping
# ---------------------------------------------------------------------------
class PreviewAndInlineMappingTests(unittest.TestCase):
    def test_map_finding_to_inline_comment_for_target_and_base_lines(self) -> None:
        comparison = pr_comparison()
        line_sets = {}
        for file_diff in comparison.analysis.files:
            target, base = set(), set()
            for hunk in file_diff.hunks:
                for line in hunk.lines:
                    if line.new_line is not None:
                        target.add(line.new_line)
                    if line.old_line is not None:
                        base.add(line.old_line)
            line_sets[file_diff.path] = {"target": target, "base": base, "has_lines": bool(file_diff.hunks)}

        mapped = map_finding_to_inline_comment(direct_finding("F-01", line=3), line_sets)
        self.assertIsNotNone(mapped)
        assert mapped is not None
        self.assertEqual(mapped["path"], "app.py")
        self.assertEqual(mapped["line"], 3)
        self.assertEqual(mapped["side"], "RIGHT")
        self.assertIn("**Code evidence:**", mapped["body"])
        self.assertIn("return os.system(cmd)", mapped["body"])
        self.assertIn("**Recommended fix:**", mapped["body"])
        self.assertIn("AI-assisted finding F-01 from security-review", mapped["body"])

        base_mapped = map_finding_to_inline_comment(
            direct_finding("F-02", line=2, side="base", evidence="x = 1"), line_sets
        )
        self.assertIsNotNone(base_mapped)
        assert base_mapped is not None
        self.assertEqual(base_mapped["line"], 2)
        self.assertEqual(base_mapped["side"], "LEFT")

    def test_unmappable_findings_never_invent_line_locations(self) -> None:
        comparison = pr_comparison()
        line_sets = {
            "app.py": {"target": {1, 2, 3}, "base": {1, 2}, "has_lines": True},
            "binary.png": {"target": set(), "base": set(), "has_lines": False},
        }
        self.assertIsNone(map_finding_to_inline_comment(direct_finding("F-01", line=99), line_sets))
        zero_line = direct_finding("F-02", line=1).model_copy(update={"line": 0, "target_line": 0})
        self.assertIsNone(map_finding_to_inline_comment(zero_line, line_sets))
        self.assertIsNone(map_finding_to_inline_comment(direct_finding("F-03", line=3, side="base"), line_sets))
        self.assertIsNone(
            map_finding_to_inline_comment(direct_finding("F-04", file_path="other.py", line=1), line_sets)
        )
        self.assertIsNone(
            map_finding_to_inline_comment(direct_finding("F-05", file_path="binary.png", line=1), line_sets)
        )

    def test_preview_maps_valid_lines_and_lists_unmapped_in_summary(self) -> None:
        comparison = pr_comparison()
        findings = [
            direct_finding("F-01", line=3, title="Shell execution"),
            direct_finding("F-02", line=2, side="base", evidence="x = 1", title="Removed line issue"),
            direct_finding("F-03", line=99, title="Unknown line"),
            direct_finding("F-04", file_path="missing.py", line=1, title="Unknown file"),
        ]
        review = direct_review(findings=findings)
        preview = build_pr_review_preview(comparison, review, pr_info(), repository="octocat/Hello-World")

        self.assertIsInstance(preview, PullRequestReviewPreview)
        self.assertFalse(preview.fallback_to_summary)
        self.assertEqual(preview.pr_number, 7)
        self.assertEqual(preview.repository, "octocat/Hello-World")
        self.assertEqual(preview.pr_title, "Add shell runner")
        self.assertEqual(preview.pr_url, PR_URL)
        self.assertEqual(preview.base_sha, BASE_SHA)
        self.assertEqual(preview.head_sha, HEAD_SHA)
        self.assertEqual(preview.finding_count, 4)
        self.assertEqual(preview.files_reviewed, 1)
        self.assertEqual(preview.inline_comment_count, 2)
        self.assertTrue(preview.inline_mapping_used)
        self.assertEqual([c["line"] for c in preview.inline_comments], [3, 2])
        self.assertEqual([c["side"] for c in preview.inline_comments], ["RIGHT", "LEFT"])
        self.assertEqual(preview.unmapped_finding_ids, ["F-03", "F-04"])
        self.assertEqual(len(preview.warnings), 1)
        self.assertIn("2 finding(s) could not be mapped", preview.warnings[0])

        body = preview.summary_body
        self.assertIn("## ReviewGuard AI review", body)
        self.assertIn("**Review type:** GitHub pull request review", body)
        self.assertIn("octocat/Hello-World #7", body)
        self.assertIn("Add shell runner", body)
        self.assertIn("**Accepted findings:** 4", body)
        self.assertIn("### Inline comments", body)
        self.assertIn("2 finding(s) are attached as inline comments", body)
        self.assertIn("### Findings not attached inline", body)
        self.assertIn("#### F-03 -", body)
        self.assertIn("`missing.py:1`", body)
        self.assertNotIn("### Findings (summary only)", body)
        self.assertIn("Generated locally by ReviewGuard AI", body)
        self.assertEqual(preview.review_status, "complete")

    def test_files_without_patches_fall_back_to_summary_only_preview(self) -> None:
        files = PR_FILES + [{"filename": "logo.png", "status": "modified"}]
        comparison = pr_comparison(files)
        review = direct_review(findings=[direct_finding("F-01", line=3, title="Shell execution")])
        preview = build_pr_review_preview(comparison, review, pr_info(), repository="octocat/Hello-World")

        self.assertTrue(preview.fallback_to_summary)
        self.assertFalse(preview.inline_mapping_used)
        self.assertEqual(preview.inline_comments, [])
        self.assertEqual(preview.unmapped_finding_ids, ["F-01"])
        self.assertEqual(preview.files_without_line_details, ["logo.png"])
        self.assertEqual(preview.files_reviewed, 2)
        self.assertTrue(any("logo.png" in warning for warning in preview.warnings))
        self.assertTrue(any("Inline comments were disabled" in warning for warning in preview.warnings))
        body = preview.summary_body
        self.assertIn("### Findings (summary only)", body)
        self.assertIn("Inline line comments were not used", body)
        self.assertIn("#### F-01 -", body)
        self.assertIn("`app.py:3`", body)
        self.assertIn("Shell execution", body)
        self.assertNotIn("### Inline comments", body)

    def test_incomplete_review_is_clearly_labelled_in_preview(self) -> None:
        comparison = pr_comparison()
        review = direct_review(
            findings=[],
            complete=False,
            review_status=ReviewStatus.PARTIAL,
            failed_agents=["security-review"],
            skipped_agents=["final-review"],
            summary="Partial summary after an agent failure.",
        )
        preview = build_pr_review_preview(comparison, review, pr_info(), repository="octocat/Hello-World")
        self.assertFalse(preview.complete)
        self.assertEqual(preview.review_status, "partial")
        self.assertIn("INCOMPLETE REVIEW", preview.summary_body)
        self.assertIn("security-review", preview.summary_body)
        self.assertIn("final-review", preview.summary_body)
        self.assertIn("Do not treat this as a complete review", preview.summary_body)
        self.assertIn("No findings were reported", preview.summary_body)

    def test_empty_diff_review_preview_reports_empty_status(self) -> None:
        comparison = pr_comparison([])
        review = direct_review(findings=[], summary="No changes to review.", empty_diff=True)
        preview = build_pr_review_preview(comparison, review, pr_info(), repository="octocat/Hello-World")
        self.assertIn("EMPTY (no changes)", preview.summary_body)
        self.assertEqual(preview.inline_comments, [])
        self.assertEqual(preview.finding_count, 0)
        self.assertFalse(preview.fallback_to_summary)

    def test_preview_can_be_built_without_pull_request_object(self) -> None:
        comparison = pr_comparison()
        review = direct_review(findings=[])
        preview = build_pr_review_preview(
            comparison,
            review,
            repository="octocat/Hello-World",
            pr_number=9,
            pr_title="Standalone preview",
            pr_url="https://github.com/octocat/Hello-World/pull/9",
        )
        self.assertEqual(preview.pr_number, 9)
        self.assertEqual(preview.pr_title, "Standalone preview")
        self.assertEqual(preview.base_sha, BASE_SHA)
        self.assertEqual(preview.head_sha, HEAD_SHA)
        self.assertIn("Standalone preview", preview.summary_body)

    def test_inline_comment_body_uses_safe_long_code_fences(self) -> None:
        tricky = direct_finding("F-01", line=3, evidence="```fenced```")
        body = build_inline_comment_body(tricky)
        self.assertIn("````text", body)
        self.assertIn("```fenced```", body)
        self.assertNotIn("<script", body.lower())


# ---------------------------------------------------------------------------
# Mocked PR review through the five-agent pipeline
# ---------------------------------------------------------------------------
class PullRequestReviewPipelineTests(unittest.TestCase):
    def test_mocked_pr_review_builds_preview_and_never_posts(self) -> None:
        client, session = make_client([FakeResponse(PR_JSON), FakeResponse(PR_FILES)])
        llm = pr_llm()

        result = run_pull_request_review(
            client,
            7,
            llm=llm,
            model="fake-model",
            include_test_inspection=False,
        )

        self.assertIsInstance(result, PullRequestReviewResult)
        self.assertEqual(result.review_type, GITHUB_PR_REVIEW_TYPE)
        self.assertEqual(result.review_type_label, GITHUB_PR_REVIEW_LABEL)
        self.assertEqual([call["agent_name"] for call in llm.calls], list(AGENT_NAMES))
        self.assertEqual([c["method"] for c in session.calls], ["GET", "GET"])
        self.assertEqual(session.post_calls, [])
        self.assertEqual(session.post_count, 0)

        review = result.review
        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(review.finding_count, 1)
        finding = review.findings[0]
        self.assertEqual(finding.file_path, "app.py")
        self.assertEqual(finding.target_line, 3)
        self.assertEqual(finding.category.value, "Security")
        self.assertEqual(review.inspected_test_files, [])

        preview = result.preview
        self.assertEqual(preview.pr_number, 7)
        self.assertEqual(preview.repository, "octocat/Hello-World")
        self.assertEqual(preview.pr_url, PR_URL)
        self.assertEqual(preview.review_status, "complete")
        self.assertTrue(preview.complete)
        self.assertFalse(preview.fallback_to_summary)
        self.assertEqual(preview.inline_comment_count, 1)
        comment = preview.inline_comments[0]
        self.assertEqual(comment["path"], "app.py")
        self.assertEqual(comment["line"], 3)
        self.assertEqual(comment["side"], "RIGHT")
        self.assertIn("User input reaches os.system", comment["body"])
        self.assertIn("return os.system(cmd)", comment["body"])
        self.assertIn("Use subprocess.run", comment["body"])
        self.assertIn("## ReviewGuard AI review", preview.summary_body)
        self.assertIn("Add shell runner", preview.summary_body)
        self.assertIn("### Inline comments", preview.summary_body)
        self.assertIn("**Status:** COMPLETE", preview.summary_body)

        # With settings omitted in tests, implicit production persistence is skipped.
        self.assertEqual(review.persistence_id, "")
        self.assertEqual(review.persistence_error, "")

    def test_pr_review_uses_authenticated_test_inspection(self) -> None:
        encoded = base64.b64encode(b"def test_run():\n    assert callable(run)\n").decode("ascii")
        tree = {
            "sha": HEAD_SHA,
            "tree": [
                {"path": "app.py", "type": "blob"},
                {"path": "tests/test_app.py", "type": "blob"},
            ],
            "truncated": False,
        }
        content = {"type": "file", "encoding": "base64", "content": encoded}
        client, session = make_client(
            [FakeResponse(PR_JSON), FakeResponse(PR_FILES), FakeResponse(tree), FakeResponse(content)],
            token=TOKEN,
        )
        llm = pr_llm()

        result = run_pull_request_review(client, 7, llm=llm, model="fake-model")

        self.assertEqual(
            [call["method"] for call in session.calls],
            ["GET", "GET", "GET", "GET"],
        )
        self.assertIn(f"/git/trees/{HEAD_SHA}", session.calls[2]["url"])
        self.assertEqual(session.calls[2]["params"], {"recursive": "1"})
        self.assertIn("/contents/tests/test_app.py", session.calls[3]["url"])
        self.assertEqual(session.calls[3]["params"], {"ref": HEAD_SHA})
        for call in session.calls:
            self.assertEqual(call["headers"]["Authorization"], f"Bearer {TOKEN}")
            self.assertNotIn(TOKEN, call["url"])
        coverage_prompt = llm.calls[3]["prompt"]
        self.assertIn("tests/test_app.py", coverage_prompt)
        self.assertIn("def test_run():", coverage_prompt)
        self.assertEqual(result.review.inspected_test_files, ["tests/test_app.py"])
        self.assertTrue(result.review.test_inspection_complete)
        self.assertEqual(session.post_calls, [])

    def test_pr_review_handles_multiple_findings_with_inline_mapping(self) -> None:
        client, session = make_client([FakeResponse(PR_JSON), FakeResponse(PR_FILES)])
        base_finding = finding_dict(
            title="Removed line introduced bug",
            description="The removed line was needed.",
            file_path="app.py",
            side="base",
            line=2,
            category="Bugs",
            severity="medium",
            confidence=0.7,
            certainty="potential",
            code_evidence="x = 1",
            recommended_fix="Keep the old value somewhere else.",
        )
        test_finding = finding_dict(
            title="run() is not covered",
            description="No test exercises run().",
            file_path="app.py",
            side="target",
            line=2,
            category="Missing Tests",
            severity="low",
            confidence=0.6,
            certainty="confirmed",
            code_evidence="def run(cmd):",
            recommended_fix="Add a test for run().",
        )
        llm = pr_llm(
            security=[
                finding_dict(
                    title="User input reaches os.system",
                    description="Input reaches the shell.",
                    file_path="app.py",
                    side="target",
                    line=3,
                    category="Security",
                    severity="high",
                    confidence=0.9,
                    certainty="confirmed",
                    code_evidence="return os.system(cmd)",
                    recommended_fix="Use subprocess.run.",
                )
            ],
            error=[base_finding],
            tests=[test_finding],
        )

        result = run_pull_request_review(
            client, 7, llm=llm, model="fake-model", include_test_inspection=False
        )

        self.assertTrue(result.review.complete)
        self.assertEqual(result.review.finding_count, 3)
        preview = result.preview
        self.assertEqual(preview.inline_comment_count, 3)
        self.assertEqual(
            sorted((c["path"], c["line"], c["side"]) for c in preview.inline_comments),
            [("app.py", 2, "LEFT"), ("app.py", 2, "RIGHT"), ("app.py", 3, "RIGHT")],
        )
        self.assertEqual(preview.unmapped_finding_ids, [])
        self.assertFalse(preview.fallback_to_summary)
        self.assertEqual(session.post_calls, [])

    def test_binary_file_in_pr_disables_inline_comments_in_pipeline(self) -> None:
        files = PR_FILES + [{"filename": "logo.png", "status": "modified"}]
        client, session = make_client([FakeResponse(PR_JSON), FakeResponse(files)])
        result = run_pull_request_review(
            client, 7, llm=pr_llm(), model="fake-model", include_test_inspection=False
        )
        preview = result.preview
        self.assertTrue(preview.fallback_to_summary)
        self.assertEqual(preview.inline_comments, [])
        self.assertEqual(preview.unmapped_finding_ids, ["F-01"])
        self.assertIn("### Findings (summary only)", preview.summary_body)
        self.assertIn("`app.py:3`", preview.summary_body)
        self.assertEqual(session.post_calls, [])

    def test_api_failure_while_loading_pr_prevents_review(self) -> None:
        client, session = make_client(
            [FakeResponse({"message": "Not Found"}, status_code=404)], token=TOKEN
        )
        llm = pr_llm()
        with self.assertRaises(GitHubNotFoundError):
            run_pull_request_review(client, 7, llm=llm, model="fake-model")
        self.assertEqual(llm.calls, [])
        self.assertEqual(session.post_calls, [])


# ---------------------------------------------------------------------------
# Confirmation gate and publication
# ---------------------------------------------------------------------------
class PublicationConfirmationGateTests(unittest.TestCase):
    def _preview(self) -> PullRequestReviewPreview:
        comparison = pr_comparison()
        review = direct_review(findings=[direct_finding("F-01", line=3, title="Shell execution")])
        return build_pr_review_preview(comparison, review, pr_info(), repository="octocat/Hello-World")

    def test_publish_without_confirmation_is_blocked_before_any_request(self) -> None:
        client, session = make_client([])
        with self.assertRaises(GitHubConfirmationError) as ctx:
            client.publish_pull_request_review(7, body="Review body", comments=[])
        self.assertIn("explicit confirmation", str(ctx.exception))
        self.assertEqual(session.calls, [])
        self.assertEqual(session.post_count, 0)

        with self.assertRaises(GitHubConfirmationError):
            client.publish_pull_request_review(7, body="Review body", confirm=False)
        with self.assertRaises(GitHubConfirmationError):
            client.publish_pull_request_review(7, body="Review body", confirm="yes")  # type: ignore[arg-type]
        self.assertEqual(session.calls, [])

    def test_publish_pr_review_helper_requires_literal_true_confirmation(self) -> None:
        client, session = make_client([])
        preview = self._preview()
        for value in (False, None, 0, "true", "yes", 1):
            with self.subTest(value=value):
                with self.assertRaises(GitHubConfirmationError):
                    publish_pr_review(client, preview, confirm=value)  # type: ignore[arg-type]
        self.assertEqual(session.calls, [])
        self.assertEqual(session.post_count, 0)

    def test_preview_generation_makes_no_requests_at_all(self) -> None:
        client, session = make_client([])
        preview = self._preview()
        self.assertEqual(preview.inline_comment_count, 1)
        self.assertEqual(session.calls, [])

    def test_confirmed_publish_sends_exactly_one_post_with_preview_payload(self) -> None:
        preview = self._preview()
        response = FakeResponse({"id": 99, "html_url": f"{PR_URL}#pullrequestreview-99", "state": "commented"})
        client, session = make_client(posts=[response], token=TOKEN)

        published = publish_pr_review(client, preview, confirm=True)

        self.assertEqual(published["id"], 99)
        self.assertEqual(published["state"], "commented")
        self.assertIn("#pullrequestreview-99", published["html_url"])
        self.assertEqual(session.get_count, 0)
        self.assertEqual(session.post_count, 1)
        self.assertEqual(len(session.calls), 1)
        call = session.calls[0]
        self.assertEqual(call["method"], "POST")
        self.assertEqual(call["url"], f"{REPO_API}/pulls/7/reviews")
        self.assertEqual(call["headers"]["Authorization"], f"Bearer {TOKEN}")
        payload = call["json"]
        self.assertEqual(payload["event"], "COMMENT")
        self.assertEqual(payload["body"], preview.summary_body.strip())
        self.assertEqual(
            payload["comments"],
            [{**comment, "body": comment["body"].strip()} for comment in preview.inline_comments],
        )
        self.assertEqual(payload["comments"][0]["body"], preview.inline_comments[0]["body"].strip())
        self.assertEqual(payload["commit_id"], HEAD_SHA)
        self.assertEqual(len(payload["comments"]), 1)
        self.assertEqual(payload["comments"][0]["path"], "app.py")
        self.assertEqual(payload["comments"][0]["line"], 3)
        self.assertEqual(payload["comments"][0]["side"], "RIGHT")

    def test_confirmed_publish_with_validated_preview_payload(self) -> None:
        preview = self._preview()
        client, session = make_client(posts=[FakeResponse({"id": 5, "html_url": "", "state": "commented"})])
        result = publish_pr_review(client, preview, confirm=True)
        self.assertEqual(result, {"id": 5, "html_url": "", "state": "commented"})
        self.assertEqual(len(session.post_calls), 1)

    def test_invalid_publication_payloads_fail_before_any_request(self) -> None:
        cases = [
            {"body": "", "comments": []},
            {"body": "   ", "comments": []},
            {"body": "Body", "comments": [{"path": "../evil.py", "line": 1, "side": "RIGHT", "body": "x"}]},
            {"body": "Body", "comments": [{"path": "app.py", "line": 0, "side": "RIGHT", "body": "x"}]},
            {"body": "Body", "comments": [{"path": "app.py", "line": 1, "side": "MIDDLE", "body": "x"}]},
            {"body": "Body", "comments": [{"path": "app.py", "line": 1, "side": "RIGHT", "body": " "}]},
            {"body": "Body", "comments": [{"path": "app.py", "line": True, "side": "RIGHT", "body": "x"}]},
            {"body": "Body", "comments": ["not-a-dict"]},
        ]
        for case in cases:
            with self.subTest(case=case):
                client, session = make_client(posts=[FakeResponse({"id": 1})])
                with self.assertRaises(GitHubError):
                    client.publish_pull_request_review(
                        7, body=case["body"], comments=case["comments"], confirm=True
                    )
                self.assertEqual(session.calls, [])

        for event in ("APPROVE", "REQUEST_CHANGES", "approve", "merge"):
            with self.subTest(event=event):
                client, session = make_client(posts=[FakeResponse({"id": 1})])
                with self.assertRaises(GitHubError) as ctx:
                    client.publish_pull_request_review(
                        7, body="Body", comments=[], event=event, confirm=True
                    )
                self.assertIn("Only COMMENT reviews", str(ctx.exception))
                self.assertEqual(session.calls, [])

    def test_publish_errors_redact_token_and_do_not_retry(self) -> None:
        client, session = make_client(
            posts=[
                FakeResponse(
                    {"message": f"Forbidden for {TOKEN}"},
                    status_code=403,
                    headers={"X-RateLimit-Remaining": "9"},
                )
            ],
            token=TOKEN,
        )
        with self.assertRaises(GitHubApiError) as ctx:
            client.publish_pull_request_review(7, body="Body", comments=[], confirm=True)
        message = str(ctx.exception)
        self.assertIn("HTTP 403", message)
        self.assertNotIn(TOKEN, message)
        self.assertIn("[REDACTED]", message)
        self.assertEqual(session.post_count, 1)

    def test_publish_rate_limit_is_typed_and_redacted(self) -> None:
        client, session = make_client(
            posts=[FakeResponse({"message": "secondary rate limit"}, status_code=429, headers={"Retry-After": "10"})],
            token=TOKEN,
        )
        with self.assertRaises(GitHubRateLimitError) as ctx:
            client.publish_pull_request_review(7, body="Body", confirm=True)
        self.assertNotIn(TOKEN, str(ctx.exception))
        self.assertEqual(session.post_count, 1)

    def test_publish_handles_non_dict_success_response(self) -> None:
        client, _ = make_client(posts=[FakeResponse(["unexpected"])])
        result = client.publish_pull_request_review(7, body="Body", confirm=True)
        self.assertEqual(result, {"id": None, "html_url": "", "state": ""})

    def test_publish_rejects_missing_preview_pr_number_without_request(self) -> None:
        client, session = make_client([])
        preview = self._preview().model_copy(update={"pr_number": 0})
        with self.assertRaises(GitHubError):
            publish_pr_review(client, preview, confirm=True)
        self.assertEqual(session.calls, [])


# ---------------------------------------------------------------------------
# Persistence and reporting for PR reviews
# ---------------------------------------------------------------------------
class PullRequestPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = replace(
            make_settings(self.tmp, database_path=self.tmp / "pr.db"),
            github_token=TOKEN,
        )

    def test_pr_review_persists_label_idempotently_and_excludes_token(self) -> None:
        first_client, first_session = make_client(
            [FakeResponse(PR_JSON), FakeResponse(PR_FILES)], token=TOKEN
        )
        first = run_pull_request_review(
            first_client,
            7,
            settings=self.settings,
            llm=pr_llm(),
            model="fake-model",
            include_test_inspection=False,
        )
        self.assertTrue(first.review.complete)
        self.assertTrue(first.review.persistence_id)
        self.assertEqual(first.review.persistence_error, "")
        self.assertEqual(first_session.post_count, 0)

        second_client, second_session = make_client(
            [FakeResponse(PR_JSON), FakeResponse(PR_FILES)], token=TOKEN
        )
        second = run_pull_request_review(
            second_client,
            7,
            settings=self.settings,
            llm=pr_llm(),
            model="fake-model",
            include_test_inspection=False,
        )
        self.assertEqual(second.review.persistence_id, first.review.persistence_id)
        self.assertEqual(second_session.post_count, 0)

        database = Database(self.settings.database_path)
        try:
            repository = ReviewRepository(database)
            items, total = repository.list_reviews()
            self.assertEqual(total, 1)
            item = items[0]
            self.assertEqual(item.review_type, "github_pr")
            self.assertEqual(item.review_type_label, "GitHub pull request review")
            self.assertEqual(item.repository_source, "github-pr")
            self.assertEqual(item.repository_name, "octocat/Hello-World")

            record = repository.get(first.review.persistence_id)
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record.repository_source, "github-pr")
            self.assertEqual(record.repository_name, "octocat/Hello-World")
            self.assertEqual(record.repository_location, PR_URL)
            self.assertEqual(record.review_type, "github_pr")
            self.assertEqual(record.review_type_label, "GitHub pull request review")
            self.assertEqual(record.base_commit.sha, BASE_SHA)
            self.assertEqual(record.target_commit.sha, HEAD_SHA)
            self.assertNotIn(TOKEN, str(record.settings))
            self.assertNotIn("ghp_", str(record.settings))
            self.assertNotIn("github_token", str(record.settings))

            document = build_report(record)
            self.assertEqual(document.metadata["review_type"], "github_pr")
            self.assertEqual(document.metadata["review_type_label"], "GitHub pull request review")
            formats = report_formats(record)
            for name, payload in formats.items():
                with self.subTest(format=name):
                    self.assertNotIn(TOKEN, payload)
                    self.assertNotIn("ghp_", payload)
                    self.assertNotIn("github_token", payload)
                    self.assertNotIn("diff --git", payload)
            self.assertIn("| Review type | GitHub pull request review |", formats["markdown"])
            self.assertIn("octocat/Hello-World", formats["markdown"])
            self.assertIn("Review type", formats["html"])
            self.assertIn("GitHub pull request review", formats["html"])
            self.assertNotIn("<script", formats["html"].lower())
            parsed = parse_json_report(formats["json"])
            self.assertEqual(parsed.metadata["review_type"], "github_pr")
            self.assertEqual(parsed.repository["source"], "github-pr")
            self.assertEqual(render_json(parsed), formats["json"])
            self.assertEqual(render_markdown(parsed), formats["markdown"])
            self.assertEqual(render_html(parsed), formats["html"])
        finally:
            database.close()


if __name__ == "__main__":
    unittest.main()
