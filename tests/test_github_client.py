"""Tests for reviewguard.integrations.github_client using a fake HTTP session."""

from __future__ import annotations

import time
import unittest
from datetime import datetime, timezone

import requests

from reviewguard.analysis.diff_analyzer import analyze_diff
from reviewguard.integrations.github_client import (
    GitHubApiError,
    GitHubClient,
    GitHubError,
    GitHubNetworkError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    github_files_to_unified_diff,
    parse_github_url,
)
from reviewguard.integrations.repository import (
    CommitComparison,
    CommitInfo,
    InvalidCommitError,
    InvalidRepositoryError,
    RepositoryError,
    compare_commits,
)

API = "https://api.github.com"
REPO_API = f"{API}/repos/octocat/Hello-World"

REPO_JSON = {
    "full_name": "octocat/Hello-World",
    "html_url": "https://github.com/octocat/Hello-World",
    "description": "My first repository on GitHub!",
    "default_branch": "master",
    "stargazers_count": 1234,
}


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
    """Returns the prepared responses in order and records every request."""

    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        item = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


def commit_json(
    sha: str,
    message: str = "Subject line\n\nBody text",
    author: str = "Mona Octocat",
    date: str = "2026-01-02T10:00:00Z",
    html_url: str | None = None,
) -> dict:
    return {
        "sha": sha,
        "commit": {"message": message, "author": {"name": author, "date": date}},
        "author": {"login": "octocat"},
        "html_url": html_url or f"https://github.com/octocat/Hello-World/commit/{sha}",
    }


def make_client(*responses, token: str | None = None):
    session = FakeSession(*responses)
    client = GitHubClient("https://github.com/octocat/Hello-World", token=token, timeout=5.0, session=session)
    return client, session


class ParseGitHubUrlTests(unittest.TestCase):
    def test_valid_urls(self) -> None:
        cases = {
            "https://github.com/octocat/Hello-World": ("octocat", "Hello-World"),
            "https://github.com/octocat/Hello-World/": ("octocat", "Hello-World"),
            "https://github.com/octocat/Hello-World.git": ("octocat", "Hello-World"),
            "https://github.com/octocat/Hello-World/tree/master/docs": ("octocat", "Hello-World"),
            "http://github.com/octocat/Hello-World": ("octocat", "Hello-World"),
            "https://www.github.com/octocat/Hello-World": ("octocat", "Hello-World"),
            "github.com/octocat/Hello-World": ("octocat", "Hello-World"),
            "octocat/Hello-World": ("octocat", "Hello-World"),
            "  https://github.com/octocat/Hello-World  ": ("octocat", "Hello-World"),
            "https://github.com/owner/my.repo.git": ("owner", "my.repo"),
            "https://github.com/my-org1/repo_name-2.0": ("my-org1", "repo_name-2.0"),
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(parse_github_url(url), expected)

    def test_invalid_urls(self) -> None:
        bad_urls = [
            "",
            "   ",
            "https://gitlab.com/owner/repo",
            "https://bitbucket.org/owner/repo",
            "https://github.com/owner",
            "https://github.com/",
            "git@github.com:owner/repo.git",
            "ssh://git@github.com/owner/repo.git",
            "ftp://github.com/owner/repo",
            "https://github.com/own er/repo",
            "not a repository",
            "owner/repo/extra",
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(InvalidRepositoryError):
                    parse_github_url(url)


class RequestHandlingTests(unittest.TestCase):
    def test_get_info_maps_fields_and_is_cached(self) -> None:
        client, session = make_client(FakeResponse(REPO_JSON))

        info = client.get_info()
        info_again = client.get_info()

        self.assertEqual(info.name, "octocat/Hello-World")
        self.assertEqual(info.source, "github")
        self.assertEqual(info.location, "https://github.com/octocat/Hello-World")
        self.assertEqual(info.web_url, "https://github.com/octocat/Hello-World")
        self.assertEqual(info.default_branch, "master")
        self.assertEqual(info.description, "My first repository on GitHub!")
        self.assertEqual(info.stars, 1234)
        self.assertIs(info, info_again)
        self.assertEqual(len(session.calls), 1)  # second call came from the cache
        self.assertEqual(session.calls[0]["url"], REPO_API)
        self.assertEqual(session.calls[0]["timeout"], 5.0)

    def test_request_headers_without_token(self) -> None:
        client, session = make_client(FakeResponse(REPO_JSON))
        client.get_info()
        headers = session.calls[0]["headers"]

        self.assertEqual(headers["User-Agent"], "ReviewGuardAI")
        self.assertEqual(headers["Accept"], "application/vnd.github+json")
        self.assertNotIn("Authorization", headers)

    def test_request_headers_with_optional_token(self) -> None:
        client, session = make_client(FakeResponse(REPO_JSON), token="secret-token")
        client.get_info()
        self.assertEqual(session.calls[0]["headers"]["Authorization"], "Bearer secret-token")

    def test_repository_not_found(self) -> None:
        client, _ = make_client(FakeResponse({"message": "Not Found"}, status_code=404))
        with self.assertRaises(GitHubNotFoundError) as ctx:
            client.get_info()
        message = str(ctx.exception)
        self.assertIn("octocat/Hello-World", message)
        self.assertIn("not found", message)
        self.assertIn("public", message)
        self.assertIsInstance(ctx.exception, RepositoryError)

    def test_server_error_includes_github_message(self) -> None:
        client, _ = make_client(FakeResponse({"message": "Server Error"}, status_code=500))
        with self.assertRaises(GitHubApiError) as ctx:
            client.get_info()
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertIn("HTTP 500", str(ctx.exception))
        self.assertIn("Server Error", str(ctx.exception))

    def test_forbidden_without_rate_limit_is_api_error(self) -> None:
        response = FakeResponse({"message": "Forbidden"}, status_code=403, headers={"X-RateLimit-Remaining": "12"})
        client, _ = make_client(response)
        with self.assertRaises(GitHubApiError) as ctx:
            client.get_info()
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertNotIsInstance(ctx.exception, GitHubRateLimitError)
        self.assertIn("HTTP 403", str(ctx.exception))
        self.assertIn("Forbidden", str(ctx.exception))

    def test_invalid_json_response(self) -> None:
        client, _ = make_client(FakeResponse(ValueError("bad json")))
        with self.assertRaises(GitHubError) as ctx:
            client.get_info()
        self.assertIn("invalid JSON", str(ctx.exception))

    def test_connection_error(self) -> None:
        client, _ = make_client(requests.ConnectionError("getaddrinfo failed"))
        with self.assertRaises(GitHubNetworkError) as ctx:
            client.get_info()
        self.assertIn("Could not connect to GitHub", str(ctx.exception))

    def test_timeout_error(self) -> None:
        client, _ = make_client(requests.Timeout("slow"))
        with self.assertRaises(GitHubNetworkError) as ctx:
            client.get_info()
        self.assertIn("did not respond within 5 seconds", str(ctx.exception))

    def test_other_request_exception(self) -> None:
        client, _ = make_client(requests.exceptions.TooManyRedirects("loop"))
        with self.assertRaises(GitHubNetworkError):
            client.get_info()


class RateLimitTests(unittest.TestCase):
    def test_rate_limit_403_with_reset_header(self) -> None:
        reset_timestamp = int(time.time()) + 600
        response = FakeResponse(
            {"message": "API rate limit exceeded"},
            status_code=403,
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset_timestamp)},
        )
        client, _ = make_client(response)

        with self.assertRaises(GitHubRateLimitError) as ctx:
            client.get_info()

        error = ctx.exception
        self.assertEqual(error.reset_at, datetime.fromtimestamp(reset_timestamp, tz=timezone.utc))
        message = str(error)
        self.assertIn("rate limit exceeded", message)
        self.assertIn("60 requests per hour", message)
        self.assertIn("GITHUB_TOKEN", message)
        self.assertIn("resets at", message)

    def test_rate_limit_429_with_retry_after(self) -> None:
        before = datetime.now(timezone.utc)
        response = FakeResponse(
            {"message": "You have exceeded a secondary rate limit"},
            status_code=429,
            headers={"Retry-After": "120"},
        )
        client, _ = make_client(response)

        with self.assertRaises(GitHubRateLimitError) as ctx:
            client.get_info()

        error = ctx.exception
        self.assertIsNotNone(error.reset_at)
        delta = (error.reset_at - before).total_seconds()
        self.assertGreaterEqual(delta, 115)
        self.assertLessEqual(delta, 125)
        self.assertIn("in about 2 minute(s)", str(error))

    def test_rate_limit_403_with_retry_after(self) -> None:
        response = FakeResponse({}, status_code=403, headers={"Retry-After": "60"})
        client, _ = make_client(response)
        with self.assertRaises(GitHubRateLimitError):
            client.get_info()

    def test_rate_limit_message_for_token_users(self) -> None:
        response = FakeResponse(
            {"message": "API rate limit exceeded"},
            status_code=403,
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "0"},
        )
        client, _ = make_client(response, token="abc")
        with self.assertRaises(GitHubRateLimitError) as ctx:
            client.get_info()
        message = str(ctx.exception)
        self.assertIn("GITHUB_TOKEN's request limit", message)
        self.assertNotIn("60 requests per hour", message)

    def test_rate_limit_is_a_repository_error(self) -> None:
        response = FakeResponse({}, status_code=429, headers={})
        client, _ = make_client(response)
        with self.assertRaises(RepositoryError):
            client.get_info()


class BranchesAndCommitsTests(unittest.TestCase):
    def test_list_branches_marks_default_first(self) -> None:
        branches = [
            {"name": "feature/login", "commit": {"sha": "b" * 40}},
            {"name": "master", "commit": {"sha": "a" * 40}},
        ]
        client, session = make_client(FakeResponse(REPO_JSON), FakeResponse(branches))

        result = client.list_branches()

        self.assertEqual([b.name for b in result], ["master", "feature/login"])
        self.assertTrue(result[0].is_default)
        self.assertFalse(result[1].is_default)
        self.assertEqual(result[1].commit_sha, "b" * 40)
        self.assertEqual(session.calls[1]["url"], f"{REPO_API}/branches")
        self.assertEqual(session.calls[1]["params"], {"per_page": 100})

    def test_list_branches_follows_pagination(self) -> None:
        next_url = f"{REPO_API}/branches?page=2"
        page_one = FakeResponse(
            [{"name": "master", "commit": {"sha": "a" * 40}}],
            links={"next": {"url": next_url}},
        )
        page_two = FakeResponse([{"name": "develop", "commit": {"sha": "c" * 40}}])
        client, session = make_client(FakeResponse(REPO_JSON), page_one, page_two)

        result = client.list_branches()

        self.assertEqual([b.name for b in result], ["master", "develop"])
        self.assertEqual(session.calls[2]["url"], next_url)
        self.assertIsNone(session.calls[2]["params"])

    def test_list_commits_maps_fields_and_sends_default_branch(self) -> None:
        sha_1, sha_2 = "1" * 40, "2" * 40
        commits = [
            commit_json(sha_1, message="Fix login bug\n\nLonger description", author="Alice", date="2026-01-05T08:00:00Z"),
            commit_json(sha_2, message="Initial commit", author="Bob", date="2026-01-01T08:00:00Z"),
        ]
        client, session = make_client(FakeResponse(REPO_JSON), FakeResponse(commits))

        result = client.list_commits(limit=5)

        self.assertEqual([c.sha for c in result], [sha_1, sha_2])
        first = result[0]
        self.assertEqual(first.title, "Fix login bug")
        self.assertEqual(first.message, "Fix login bug\n\nLonger description")
        self.assertEqual(first.author, "Alice")
        self.assertEqual(first.date, "2026-01-05T08:00:00Z")
        self.assertEqual(first.short_sha, sha_1[:7])
        self.assertEqual(first.web_url, f"https://github.com/octocat/Hello-World/commit/{sha_1}")
        self.assertEqual(session.calls[1]["url"], f"{REPO_API}/commits")
        self.assertEqual(session.calls[1]["params"], {"per_page": 5, "sha": "master"})

    def test_list_commits_for_specific_branch_and_limit(self) -> None:
        commits = [commit_json(str(i) * 40) for i in range(1, 6)]
        client, session = make_client(FakeResponse(REPO_JSON), FakeResponse(commits))

        result = client.list_commits(limit=3, branch="feature/login")

        self.assertEqual(len(result), 3)
        self.assertEqual(session.calls[1]["params"], {"per_page": 3, "sha": "feature/login"})

    def test_list_commits_for_empty_repository(self) -> None:
        response = FakeResponse({"message": "Git Repository is empty."}, status_code=409)
        client, _ = make_client(FakeResponse(REPO_JSON), response)

        self.assertEqual(client.list_commits(), [])

    def test_list_commits_for_unknown_branch(self) -> None:
        response = FakeResponse({"message": "No commit found for SHA: nope"}, status_code=422)
        client, _ = make_client(FakeResponse(REPO_JSON), response)
        with self.assertRaises(GitHubApiError) as ctx:
            client.list_commits(branch="nope")
        self.assertEqual(ctx.exception.status_code, 422)

    def test_list_commits_unexpected_payload(self) -> None:
        client, _ = make_client(FakeResponse(REPO_JSON), FakeResponse({"not": "a list"}))
        with self.assertRaises(GitHubError):
            client.list_commits()


class ResolveCommitTests(unittest.TestCase):
    SHA = "a" * 40

    def test_resolve_commit_by_sha(self) -> None:
        client, session = make_client(FakeResponse(commit_json(self.SHA, message="A commit")))

        commit = client.resolve_commit(self.SHA)

        self.assertEqual(commit.sha, self.SHA)
        self.assertEqual(commit.title, "A commit")
        self.assertEqual(session.calls[0]["url"], f"{REPO_API}/commits/{self.SHA}")

    def test_resolve_commit_quotes_branch_names_with_slashes(self) -> None:
        client, session = make_client(FakeResponse(commit_json(self.SHA)))
        client.resolve_commit("feature/login")
        self.assertEqual(session.calls[0]["url"], f"{REPO_API}/commits/feature%2Flogin")

    def test_resolve_commit_rejects_empty_and_malformed_refs_without_request(self) -> None:
        client, session = make_client(FakeResponse(commit_json(self.SHA)))
        for ref in ("", "   ", "has space", "x" * 201):
            with self.subTest(ref=ref):
                with self.assertRaises(InvalidCommitError):
                    client.resolve_commit(ref)
        self.assertEqual(session.calls, [])

    def test_unknown_commit_reference_422(self) -> None:
        response = FakeResponse({"message": "No commit found for SHA: nope"}, status_code=422)
        client, _ = make_client(response)
        with self.assertRaises(InvalidCommitError) as ctx:
            client.resolve_commit("nope")
        self.assertIn("'nope'", str(ctx.exception))
        self.assertIn("octocat/Hello-World", str(ctx.exception))

    def test_unknown_commit_reference_404(self) -> None:
        client, _ = make_client(FakeResponse({"message": "Not Found"}, status_code=404))
        with self.assertRaises(InvalidCommitError):
            client.resolve_commit("deadbeef")

    def test_empty_repository_409_is_invalid_commit(self) -> None:
        client, _ = make_client(FakeResponse({"message": "Git Repository is empty."}, status_code=409))
        with self.assertRaises(InvalidCommitError):
            client.resolve_commit("master")

    def test_rate_limit_propagates_during_resolve(self) -> None:
        response = FakeResponse({"message": "rate limit"}, status_code=403, headers={"X-RateLimit-Remaining": "0"})
        client, _ = make_client(response)
        with self.assertRaises(GitHubRateLimitError):
            client.resolve_commit("master")


BASE_SHA = "b" * 40
TARGET_SHA = "c" * 40

COMPARE_JSON = {
    "status": "diverged",
    "files": [
        {
            "filename": "new_file.py",
            "status": "added",
            "additions": 2,
            "deletions": 0,
            "patch": "@@ -0,0 +1,2 @@\n+VALUE = 42\n+print(VALUE)",
        },
        {
            "filename": "app.py",
            "status": "modified",
            "additions": 2,
            "deletions": 1,
            "patch": (
                "@@ -1,5 +1,6 @@\n"
                " def greet(name):\n"
                '-    return "Hello " + name\n'
                '+    greeting = "Hello " + name\n'
                "+    return greeting\n"
                " \n"
                ' print(greet("World"))\n'
                " # end"
            ),
        },
        {
            "filename": "old.py",
            "status": "removed",
            "additions": 0,
            "deletions": 2,
            "patch": "@@ -1,2 +0,0 @@\n-first\n-second",
        },
        {
            "filename": "new_name.py",
            "previous_filename": "old_name.py",
            "status": "renamed",
            "additions": 1,
            "deletions": 0,
            "patch": "@@ -1,2 +1,3 @@\n import os\n+import sys\n x = 1",
        },
        {"filename": "big.bin", "status": "modified", "additions": 0, "deletions": 0},
        {"filename": "ignored.txt", "status": "unchanged", "additions": 0, "deletions": 0},
    ],
}


class CompareTests(unittest.TestCase):
    def test_get_diff_builds_unified_diff_with_accurate_line_numbers(self) -> None:
        client, session = make_client(FakeResponse(COMPARE_JSON))

        diff_text = client.get_diff(BASE_SHA, TARGET_SHA)

        self.assertEqual(session.calls[0]["url"], f"{REPO_API}/compare/{BASE_SHA}...{TARGET_SHA}")
        analysis = analyze_diff(diff_text)

        self.assertEqual([f.path for f in analysis.files], ["new_file.py", "app.py", "old.py", "new_name.py", "big.bin"])
        self.assertEqual([f.path for f in analysis.added_files], ["new_file.py"])
        self.assertEqual([f.path for f in analysis.modified_files], ["app.py", "big.bin"])
        self.assertEqual([f.path for f in analysis.deleted_files], ["old.py"])
        self.assertEqual([f.path for f in analysis.renamed_files], ["new_name.py"])
        self.assertEqual((analysis.total_added_lines, analysis.total_removed_lines), (5, 3))

        added = analysis.added_files[0]
        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in added.hunks[0].lines],
            [("added", "VALUE = 42", None, 1), ("added", "print(VALUE)", None, 2)],
        )

        modified = analysis.modified_files[0]
        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in modified.hunks[0].lines],
            [
                ("context", "def greet(name):", 1, 1),
                ("removed", '    return "Hello " + name', 2, None),
                ("added", '    greeting = "Hello " + name', None, 2),
                ("added", "    return greeting", None, 3),
                ("context", "", 3, 4),
                ("context", 'print(greet("World"))', 4, 5),
                ("context", "# end", 5, 6),
            ],
        )

        deleted = analysis.deleted_files[0]
        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in deleted.hunks[0].lines],
            [("removed", "first", 1, None), ("removed", "second", 2, None)],
        )

        renamed = analysis.renamed_files[0]
        self.assertEqual((renamed.old_path, renamed.new_path), ("old_name.py", "new_name.py"))
        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in renamed.hunks[0].lines],
            [("context", "import os", 1, 1), ("added", "import sys", None, 2), ("context", "x = 1", 2, 3)],
        )

        without_patch = analysis.modified_files[1]
        self.assertEqual(without_patch.path, "big.bin")
        self.assertEqual(without_patch.hunks, ())
        self.assertFalse(without_patch.has_line_details)
        self.assertEqual(len(analysis.files_without_line_details), 1)

    def test_compare_commits_validates_refs_then_compares_resolved_shas(self) -> None:
        base_commit = FakeResponse(commit_json(BASE_SHA, message="Base commit"))
        target_commit = FakeResponse(commit_json(TARGET_SHA, message="Target commit"))
        compare_response = FakeResponse(COMPARE_JSON)
        client, session = make_client(base_commit, target_commit, compare_response)

        comparison = compare_commits(client, "main", "feature/x")

        self.assertEqual(comparison.base.sha, BASE_SHA)
        self.assertEqual(comparison.base.title, "Base commit")
        self.assertEqual(comparison.target.sha, TARGET_SHA)
        self.assertEqual(comparison.target.title, "Target commit")
        self.assertEqual(comparison.analysis.total_added_lines, 5)
        self.assertEqual(comparison.analysis.total_removed_lines, 3)
        self.assertEqual(comparison.raw_diff, github_files_to_unified_diff(COMPARE_JSON["files"]))
        self.assertEqual(session.calls[0]["url"], f"{REPO_API}/commits/main")
        self.assertEqual(session.calls[1]["url"], f"{REPO_API}/commits/feature%2Fx")
        self.assertEqual(session.calls[2]["url"], f"{REPO_API}/compare/{BASE_SHA}...{TARGET_SHA}")

    def test_compare_commits_reports_which_reference_is_invalid(self) -> None:
        invalid = FakeResponse({"message": "No commit found for SHA: nope"}, status_code=422)
        client, session = make_client(invalid)
        with self.assertRaises(InvalidCommitError) as ctx:
            compare_commits(client, "nope", "main")
        self.assertIn("'nope'", str(ctx.exception))
        self.assertEqual(len(session.calls), 1)

    def test_compare_commits_with_same_commit_makes_no_compare_call(self) -> None:
        commit = commit_json(BASE_SHA, message="Same commit")
        client, session = make_client(FakeResponse(commit), FakeResponse(commit))

        comparison = compare_commits(client, "main", BASE_SHA)

        self.assertEqual(comparison.raw_diff, "")
        self.assertTrue(comparison.analysis.is_empty)
        self.assertEqual(len(session.calls), 2)

    def test_compare_not_found_or_unprocessable_becomes_invalid_commit(self) -> None:
        for status in (404, 422):
            with self.subTest(status=status):
                client, _ = make_client(FakeResponse({"message": "Not Found"}, status_code=status))
                with self.assertRaises(InvalidCommitError):
                    client.get_diff(BASE_SHA, TARGET_SHA)

    def test_compare_rate_limit_propagates(self) -> None:
        response = FakeResponse({"message": "rate limit"}, status_code=429, headers={"Retry-After": "30"})
        client, _ = make_client(response)
        with self.assertRaises(GitHubRateLimitError):
            client.get_diff(BASE_SHA, TARGET_SHA)

    def test_get_diff_with_empty_refs_or_same_ref(self) -> None:
        client, session = make_client(FakeResponse(COMPARE_JSON))
        self.assertEqual(client.get_diff("abc", "abc"), "")
        with self.assertRaises(InvalidCommitError):
            client.get_diff("", "abc")
        with self.assertRaises(InvalidCommitError):
            client.get_diff("abc", "  ")
        self.assertEqual(session.calls, [])

    def test_compare_with_no_files(self) -> None:
        client, _ = make_client(FakeResponse({"status": "identical", "files": []}))
        self.assertEqual(client.get_diff(BASE_SHA, TARGET_SHA), "")
        self.assertTrue(analyze_diff(client.get_diff(BASE_SHA, TARGET_SHA)).is_empty)

    def test_copied_file_is_treated_as_added(self) -> None:
        files = [
            {
                "filename": "copy.py",
                "previous_filename": "original.py",
                "status": "copied",
                "patch": "@@ -0,0 +1,1 @@\n+x = 1",
            }
        ]
        analysis = analyze_diff(github_files_to_unified_diff(files))
        self.assertEqual([f.path for f in analysis.added_files], ["copy.py"])
        self.assertIsNone(analysis.added_files[0].old_path)

    def test_unexpected_compare_payload(self) -> None:
        client, _ = make_client(FakeResponse(["not", "a", "dict"]))
        with self.assertRaises(GitHubError):
            client.get_diff(BASE_SHA, TARGET_SHA)


class RepositoryFileTests(unittest.TestCase):
    """Read-only list_files()/read_file() used by the Phase 3 test inspector."""

    TREE_JSON = {
        "sha": TARGET_SHA,
        "truncated": False,
        "tree": [
            {"path": "reviewguard", "type": "tree", "sha": "t1"},
            {"path": "app.py", "type": "blob", "sha": "b1"},
            {"path": "tests", "type": "tree", "sha": "t2"},
            {"path": "tests/test_app.py", "type": "blob", "sha": "b2"},
        ],
    }

    def test_list_files_with_full_sha_uses_tree_api(self) -> None:
        client, session = make_client(FakeResponse(self.TREE_JSON))
        files = client.list_files(TARGET_SHA)
        self.assertEqual(files, ["app.py", "tests/test_app.py"])
        self.assertEqual(len(session.calls), 1)
        call = session.calls[0]
        self.assertEqual(call["url"], f"{REPO_API}/git/trees/{TARGET_SHA}")
        self.assertEqual(call["params"], {"recursive": "1"})

    def test_list_files_with_branch_first_resolves_commit(self) -> None:
        tree_json = {"tree": [{"path": "a.py", "type": "blob"}], "truncated": False}
        client, session = make_client(FakeResponse(commit_json(TARGET_SHA)), FakeResponse(tree_json))
        self.assertEqual(client.list_files("main"), ["a.py"])
        self.assertEqual(len(session.calls), 2)
        self.assertEqual(session.calls[0]["url"], f"{REPO_API}/commits/main")
        self.assertEqual(session.calls[1]["url"], f"{REPO_API}/git/trees/{TARGET_SHA}")

    def test_list_files_rejects_empty_ref_and_truncated_tree(self) -> None:
        client, session = make_client(FakeResponse({"tree": [], "truncated": True}))
        with self.assertRaises(InvalidCommitError):
            client.list_files("   ")
        with self.assertRaises(GitHubError) as ctx:
            client.list_files(TARGET_SHA)
        self.assertIn("truncated", str(ctx.exception))
        self.assertEqual(len(session.calls), 1)

    def test_list_files_unexpected_payload(self) -> None:
        client, _ = make_client(FakeResponse(["not", "a", "dict"]))
        with self.assertRaises(GitHubError):
            client.list_files(TARGET_SHA)

    def test_read_file_decodes_base64_and_caches(self) -> None:
        import base64

        content = "def test_app():\n    assert True\n"
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        payload = {"type": "file", "encoding": "base64", "content": encoded}
        client, session = make_client(FakeResponse(payload))

        first = client.read_file("tests/test_app.py", TARGET_SHA)
        second = client.read_file("tests/test_app.py", TARGET_SHA)

        self.assertEqual(first, content)
        self.assertEqual(second, content)
        self.assertEqual(len(session.calls), 1)  # second read came from the cache
        call = session.calls[0]
        self.assertEqual(call["url"], f"{REPO_API}/contents/tests/test_app.py")
        self.assertEqual(call["params"], {"ref": TARGET_SHA})

    def test_read_file_missing_or_directory_returns_none(self) -> None:
        client, session = make_client(FakeResponse({"message": "Not Found"}, status_code=404))
        self.assertIsNone(client.read_file("tests/test_missing.py", TARGET_SHA))
        # The 404 result is cached too.
        self.assertIsNone(client.read_file("tests/test_missing.py", TARGET_SHA))
        self.assertEqual(len(session.calls), 1)

        directory_client, _ = make_client(FakeResponse([{"name": "a.py", "type": "file"}]))
        self.assertIsNone(directory_client.read_file("tests", TARGET_SHA))

        large_client, _ = make_client(FakeResponse({"type": "file", "encoding": "none", "content": ""}))
        self.assertIsNone(large_client.read_file("big.py", TARGET_SHA))

    def test_read_file_rejects_unsafe_paths_without_request(self) -> None:
        client, session = make_client()
        for path in ("../secret.txt", "/etc/passwd", "", "a/../../b"):
            with self.subTest(path=path):
                self.assertIsNone(client.read_file(path, TARGET_SHA))
        self.assertIsNone(client.read_file("app.py", "  "))
        self.assertEqual(session.calls, [])

    def test_read_file_propagates_rate_limit(self) -> None:
        response = FakeResponse({"message": "rate limit"}, status_code=429, headers={"Retry-After": "30"})
        client, _ = make_client(response)
        with self.assertRaises(GitHubRateLimitError):
            client.read_file("app.py", TARGET_SHA)

    def test_list_files_and_read_file_work_with_inspector(self) -> None:
        import base64

        from reviewguard.agents.context import build_review_context
        from reviewguard.agents.test_inspector import inspect_test_files

        diff = (
            "diff --git a/tests/test_app.py b/tests/test_app.py\n"
            "--- a/tests/test_app.py\n+++ b/tests/test_app.py\n"
            "@@ -1 +1,2 @@\n def test_app():\n+    assert True\n"
        )
        comparison = CommitComparison(
            base=CommitInfo(sha=BASE_SHA, title="base", author="a", date="2026-01-01T00:00:00Z", message="base"),
            target=CommitInfo(sha=TARGET_SHA, title="target", author="a", date="2026-01-02T00:00:00Z", message="target"),
            raw_diff=diff,
            analysis=analyze_diff(diff),
        )
        content = "def test_app():\n    assert True\n"
        tree = {"tree": [{"path": "app.py", "type": "blob"}, {"path": "tests/test_app.py", "type": "blob"}]}
        contents = {"type": "file", "encoding": "base64", "content": base64.b64encode(content.encode()).decode()}
        client, _ = make_client(FakeResponse(tree), FakeResponse(contents))

        inspection = inspect_test_files(build_review_context(comparison), client)

        self.assertTrue(inspection.complete)
        self.assertEqual(inspection.inspected_paths, ("tests/test_app.py",))
        self.assertIn("assert True", inspection.inspected_files[0].content)


if __name__ == "__main__":
    unittest.main()
