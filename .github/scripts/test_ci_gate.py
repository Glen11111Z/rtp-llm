"""Unit tests for ci_gate package (mock HTTP, no network calls)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from ci_gate.__main__ import main
from ci_gate.ci import pre_check_status, trigger_ci, wait_status
from ci_gate.ci_service import BranchNotFoundError, collect_status_tokens, parse_ci_status
from ci_gate.common import GateError, is_true
from ci_gate.merge import check_merge_conflicts, trigger_merge, wait_merge
from ci_gate.review import (
    AI_REVIEW_RECEIPT_ENV,
    _check_issue_comments_qualified,
    check_review_qualified,
    latest_fresh_reviews,
    resolve_context,
)

AI_REVIEW_HEAD = "a" * 40


def ai_ci_review():
    return {
        "id": 73,
        "user": {"login": "rtp-llm-review-bot", "id": 317816634, "type": "User"},
        "author_association": "COLLABORATOR",
        "commit_id": AI_REVIEW_HEAD,
        "state": "COMMENTED",
        "submitted_at": "2026-12-10T03:00:00Z",
        "body": (
            "<!-- rtp-llm-agent-platform:ci-ready v1 pr=42 "
            f"head={AI_REVIEW_HEAD} run=81 after=0 -->\n"
            "AI Review completed."
        ),
    }


def ai_ci_pr():
    return {
        "user": {"id": 90, "login": "author"},
        "state": "open",
        "draft": False,
        "base": {"ref": "main", "repo": {"full_name": "alibaba/rtp-llm"}},
        "head": {
            "sha": AI_REVIEW_HEAD,
            "repo": {"clone_url": "https://github.com/org/repo.git"},
        },
        "mergeable": True,
    }


# ---------------------------------------------------------------------------
# common.is_true
# ---------------------------------------------------------------------------
class TestIsTrue(unittest.TestCase):
    def test_true_string(self):
        self.assertTrue(is_true("true"))
        self.assertTrue(is_true("True"))
        self.assertTrue(is_true("TRUE"))

    def test_false_string(self):
        self.assertFalse(is_true("false"))
        self.assertFalse(is_true("False"))
        self.assertFalse(is_true(""))

    def test_bool(self):
        self.assertTrue(is_true(True))
        self.assertFalse(is_true(False))

    def test_none(self):
        self.assertFalse(is_true(None))


# ---------------------------------------------------------------------------
# ci_service.collect_status_tokens
# ---------------------------------------------------------------------------
class TestCollectStatusTokens(unittest.TestCase):
    def test_plain_string(self):
        self.assertEqual(collect_status_tokens("SUCCESS"), ["SUCCESS"])

    def test_none(self):
        self.assertEqual(collect_status_tokens(None), [])

    def test_dict_with_status_key(self):
        self.assertEqual(collect_status_tokens({"status": "DONE"}), ["DONE"])

    def test_nested_dict(self):
        tokens = collect_status_tokens({"outer": {"status": "RUNNING"}})
        self.assertIn("RUNNING", tokens)

    def test_list(self):
        tokens = collect_status_tokens(["SUCCESS", "DONE"])
        self.assertEqual(tokens, ["SUCCESS", "DONE"])

    def test_status_map(self):
        tokens = collect_status_tokens(
            {"job1": "SUCCESS", "job2": "FAILED"}, status_map=True
        )
        self.assertIn("SUCCESS", tokens)
        self.assertIn("FAILED", tokens)


# ---------------------------------------------------------------------------
# ci_service.parse_ci_status
# ---------------------------------------------------------------------------
class TestParseCiStatus(unittest.TestCase):
    def test_done(self):
        status, _ = parse_ci_status({"status": "SUCCESS"})
        self.assertEqual(status, "DONE")

    def test_failed(self):
        status, _ = parse_ci_status({"status": "FAILED"})
        self.assertEqual(status, "FAILED")

    def test_running(self):
        status, _ = parse_ci_status({"status": "RUNNING"})
        self.assertEqual(status, "RUNNING")

    def test_pending(self):
        status, _ = parse_ci_status({"status": "PENDING"})
        self.assertEqual(status, "PENDING")

    def test_unknown_null(self):
        status, _ = parse_ci_status({"status": None})
        self.assertEqual(status, "UNKNOWN")

    def test_nested_json_string(self):
        inner = json.dumps({"status": "DONE"})
        status, _ = parse_ci_status({"status": inner})
        self.assertEqual(status, "DONE")

    def test_complex_status_map(self):
        status, _ = parse_ci_status(
            {"status": {"job1": {"status": "SUCCESS"}, "job2": {"status": "SUCCESS"}}}
        )
        self.assertEqual(status, "DONE")

    def test_mixed_status_map_with_failure(self):
        status, _ = parse_ci_status(
            {"status": {"job1": {"status": "SUCCESS"}, "job2": {"status": "FAILED"}}}
        )
        self.assertEqual(status, "FAILED")

    def test_timeout_status(self):
        status, _ = parse_ci_status({"status": "TIMEOUT"})
        self.assertEqual(status, "FAILED")

    def test_canceled_status(self):
        status, _ = parse_ci_status({"status": "CANCELED"})
        self.assertEqual(status, "FAILED")

    def test_all_not_run_is_failed(self):
        status, _ = parse_ci_status({"status": "NOT_RUN"})
        self.assertEqual(status, "FAILED")

    def test_all_skipped_is_failed(self):
        status, _ = parse_ci_status({"status": "SKIPPED"})
        self.assertEqual(status, "FAILED")

    def test_all_jobs_not_run_map_is_failed(self):
        status, _ = parse_ci_status(
            {"status": {"job1": {"status": "NOT_RUN"}, "job2": {"status": "SKIPPED"}}}
        )
        self.assertEqual(status, "FAILED")

    def test_success_with_skipped_is_done(self):
        status, _ = parse_ci_status(
            {"status": {"job1": {"status": "SUCCESS"}, "job2": {"status": "SKIPPED"}}}
        )
        self.assertEqual(status, "DONE")

    def test_success_with_not_run_is_done(self):
        status, _ = parse_ci_status(
            {"status": {"job1": {"status": "SUCCESS"}, "job2": {"status": "NOT_RUN"}}}
        )
        self.assertEqual(status, "DONE")


# ---------------------------------------------------------------------------
# review.latest_fresh_reviews
# ---------------------------------------------------------------------------
class TestLatestFreshReviews(unittest.TestCase):
    def _review(self, login, state, commit_id="abc123", user_type="User", review_id=1, body="",
                association="MEMBER"):
        return {
            "id": review_id,
            "user": {"login": login, "type": user_type},
            "state": state,
            "commit_id": commit_id,
            "body": body,
            "author_association": association,
        }

    def test_filters_wrong_commit(self):
        reviews = [self._review("alice", "APPROVED", commit_id="other")]
        result = latest_fresh_reviews(reviews, "abc123", "author")
        self.assertEqual(result, [])

    def test_filters_bot(self):
        reviews = [self._review("bot", "APPROVED", user_type="Bot")]
        result = latest_fresh_reviews(reviews, "abc123", "author")
        self.assertEqual(result, [])

    def test_filters_untrusted_association(self):
        reviews = [
            self._review("stranger", "APPROVED", association="NONE"),
            self._review("drive-by", "CHANGES_REQUESTED", association="FIRST_TIME_CONTRIBUTOR", review_id=2),
            self._review("forker", "APPROVED", association="CONTRIBUTOR", review_id=3),
            self._review("no-assoc", "APPROVED", association="", review_id=4),
        ]
        result = latest_fresh_reviews(reviews, "abc123", "author")
        self.assertEqual(result, [])

    def test_keeps_trusted_associations(self):
        reviews = [
            self._review("owner", "APPROVED", association="OWNER", review_id=1),
            self._review("member", "APPROVED", association="MEMBER", review_id=2),
            self._review("collab", "APPROVED", association="COLLABORATOR", review_id=3),
        ]
        result = latest_fresh_reviews(reviews, "abc123", "author")
        self.assertEqual(len(result), 3)

    def test_filters_author_comment(self):
        reviews = [self._review("author", "COMMENTED")]
        result = latest_fresh_reviews(reviews, "abc123", "author")
        self.assertEqual(result, [])

    def test_keeps_latest_per_user(self):
        reviews = [
            self._review("alice", "COMMENTED", review_id=1),
            self._review("alice", "APPROVED", review_id=2),
        ]
        result = latest_fresh_reviews(reviews, "abc123", "author")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["state"], "APPROVED")

    def test_multiple_users(self):
        reviews = [
            self._review("alice", "APPROVED", review_id=1),
            self._review("bob", "CHANGES_REQUESTED", review_id=2),
        ]
        result = latest_fresh_reviews(reviews, "abc123", "author")
        self.assertEqual(len(result), 2)


# ---------------------------------------------------------------------------
# review.check_review_qualified (mocked)
# ---------------------------------------------------------------------------
class TestCheckReviewQualified(unittest.TestCase):
    def _mock_pr(self, author="author"):
        return {"user": {"login": author}}

    def _mock_reviews(self, reviews):
        return reviews

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_approved(self, mock_get, mock_pages):
        mock_get.return_value = self._mock_pr()
        mock_pages.return_value = [
            {"id": 1, "user": {"login": "reviewer", "type": "User"},
             "state": "APPROVED", "commit_id": "sha1", "body": "", "author_association": "MEMBER"}
        ]
        result = check_review_qualified("1", "repo", "sha1", "token", "LLLLKKKK")
        self.assertTrue(result)

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_changes_requested(self, mock_get, mock_pages):
        mock_get.return_value = self._mock_pr()
        mock_pages.return_value = [
            {"id": 1, "user": {"login": "reviewer", "type": "User"},
             "state": "CHANGES_REQUESTED", "commit_id": "sha1", "body": "", "author_association": "MEMBER"}
        ]
        result = check_review_qualified("1", "repo", "sha1", "token", "LLLLKKKK")
        self.assertFalse(result)

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_lgtm_comment(self, mock_get, mock_pages):
        mock_get.return_value = self._mock_pr()
        mock_pages.return_value = [
            {"id": 1, "user": {"login": "LLLLKKKK", "type": "User"},
             "state": "COMMENTED", "commit_id": "sha1",
             "body": "lgtm ready to ci please", "author_association": "MEMBER"}
        ]
        result = check_review_qualified("1", "repo", "sha1", "token", "LLLLKKKK")
        self.assertTrue(result)

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_no_reviews(self, mock_get, mock_pages):
        mock_get.return_value = self._mock_pr()
        mock_pages.return_value = []
        result = check_review_qualified("1", "repo", "sha1", "token", "LLLLKKKK")
        self.assertFalse(result)

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_no_run_id_skips_comment_path(self, mock_get, mock_pages):
        """Without a run id there is no trustworthy anchor, so comments are skipped."""
        mock_get.return_value = self._mock_pr()
        mock_pages.return_value = []
        self.assertFalse(check_review_qualified("1", "repo", "sha1", "token", "LLLLKKKK"))
        paths = [call.args[1] for call in mock_pages.call_args_list]
        self.assertEqual(paths, ["/pulls/1/reviews"])


# ---------------------------------------------------------------------------
# review._check_issue_comments_qualified (mocked)
# ---------------------------------------------------------------------------
class TestCheckIssueCommentsQualified(unittest.TestCase):
    PUSHED_AT = "2025-04-20T10:00:00Z"
    RUN_RESPONSE = {"created_at": PUSHED_AT}

    def _comment(self, login="LLLLKKKK", body="lgtm ready to ci", updated_at="2025-04-20T12:00:00Z"):
        return {"user": {"login": login}, "body": body, "updated_at": updated_at}

    def _check(self, comments, lgtm_user="LLLLKKKK", pr_author="", run_id="42",
               run_response=None):
        with patch("ci_gate.review.github_get",
                   return_value=self.RUN_RESPONSE if run_response is None else run_response), \
             patch("ci_gate.review.github_get_pages", return_value=comments):
            return _check_issue_comments_qualified(
                "1", "repo", "token", lgtm_user, pr_author, run_id)

    def test_comment_after_push_qualifies(self):
        self.assertTrue(self._check([self._comment()]))

    def test_comment_before_push_rejected(self):
        self.assertFalse(self._check([self._comment(updated_at="2025-04-20T09:00:00Z")]))

    def test_backdated_commit_cannot_revive_stale_comment(self):
        """The anchor is the run creation time, so commit dates cannot shift it."""
        stale = self._comment(updated_at="2025-04-20T09:59:59Z")
        self.assertFalse(self._check([stale]))

    def test_wrong_author_rejected(self):
        self.assertFalse(self._check([self._comment(login="other-user")]))

    def test_missing_phrase_rejected(self):
        self.assertFalse(self._check([self._comment(body="looks good")]))

    def test_no_comments(self):
        self.assertFalse(self._check([]))

    def test_case_insensitive_phrase(self):
        self.assertTrue(self._check([self._comment(body="LGTM Ready To CI")]))

    def test_picks_latest_matching_comment(self):
        comments = [
            self._comment(updated_at="2025-04-20T11:00:00Z"),
            self._comment(updated_at="2025-04-20T14:00:00Z"),
        ]
        self.assertTrue(self._check(comments))

    def test_multi_lgtm_users_second_user_qualifies(self):
        self.assertTrue(self._check([self._comment(login="netaddi")], lgtm_user="LLLLKKKK,netaddi"))

    def test_pr_author_self_lgtm_rejected(self):
        self.assertFalse(self._check(
            [self._comment(login="netaddi")], lgtm_user="LLLLKKKK,netaddi", pr_author="netaddi"))

    def test_missing_run_id_rejected(self):
        self.assertFalse(self._check([self._comment()], run_id=""))

    def test_run_without_created_at_rejected(self):
        self.assertFalse(self._check([self._comment()], run_response={}))



# ---------------------------------------------------------------------------
# review.resolve_context — issue_comment event
# ---------------------------------------------------------------------------
class TestResolveContextIssueComment(unittest.TestCase):
    """Verify resolve_context works for issue_comment events where head_sha
    and clone_url are absent from the event payload."""

    def _base_args(self, **overrides):
        defaults = {
            "event_name": "issue_comment",
            "repository": "org/repo",
            "github_token": "tok",
            "input_pr_number": "",
            "input_head_sha": "",
            "input_skip_review": "false",
            "event_head_sha": "",
            "event_pr_number": "42",
            "event_clone_url": "",
            "lgtm_user": "LLLLKKKK",
            "run_id": "",
            "output_file": "",
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("ci_gate.review.check_review_qualified")
    @patch("ci_gate.review.github_get")
    def test_issue_comment_resolves_head_from_pr(self, mock_get, mock_qualified):
        mock_get.return_value = {
            "user": {"login": "author"},
            "head": {"sha": "abc111", "repo": {"clone_url": "https://github.com/org/repo.git"}},
            "state": "open",
        }
        mock_qualified.return_value = True
        with tempfile.NamedTemporaryFile(mode="r+") as output:
            result = resolve_context(self._base_args(output_file=output.name))
            output.seek(0)
            contents = output.read()
        self.assertEqual(result, 0)
        self.assertIn("head_sha=abc111", contents)
        self.assertIn("clone_url=https://github.com/org/repo.git", contents)
        self.assertIn("qualified=true", contents)
        mock_qualified.assert_called_once_with(
            "42", "org/repo", "abc111", "tok", "LLLLKKKK", "", automatic_ci=False
        )

    @patch("ci_gate.review.check_review_qualified")
    @patch("ci_gate.review.github_get")
    def test_issue_comment_unqualified_returns_1(self, mock_get, mock_qualified):
        mock_get.return_value = {
            "user": {"login": "author"},
            "head": {"sha": "abc111", "repo": {"clone_url": "url"}},
            "state": "open",
        }
        mock_qualified.return_value = False
        with tempfile.NamedTemporaryFile(mode="r+") as output:
            result = resolve_context(self._base_args(output_file=output.name))
            output.seek(0)
            contents = output.read()
        self.assertEqual(result, 1)
        self.assertIn("qualified=false", contents)


# ---------------------------------------------------------------------------
# review.resolve_context — qualified=false must return 1 (not 0!)
# ---------------------------------------------------------------------------
class TestResolveContext(unittest.TestCase):
    """Verify that resolve_context returns 1 (failure) whenever qualified=false,
    so the GitHub Actions job does NOT report SUCCESS for unapproved code."""

    def _base_args(self, **overrides):
        defaults = {
            "event_name": "pull_request",
            "repository": "org/repo",
            "github_token": "tok",
            "input_pr_number": "",
            "input_head_sha": "",
            "input_skip_review": "false",
            "event_head_sha": "aaa111",
            "event_pr_number": "42",
            "event_clone_url": "https://github.com/org/repo.git",
            "lgtm_user": "LLLLKKKK",
            "run_id": "",
            "output_file": "/dev/null",
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_native_ci_requires_a_fresh_receipt_from_the_review_account(
        self, get_pr, list_reviews
    ):
        valid = ai_ci_review()
        pr = ai_ci_pr()
        get_pr.side_effect = lambda repo, path, context, token: (
            pr if path.startswith("/pulls/") else {"created_at": "2026-12-10T02:00:00Z"}
        )
        args = self._base_args(
            repository="alibaba/rtp-llm", event_head_sha=AI_REVIEW_HEAD, run_id="456"
        )
        for changed, expected in (
            ({}, 0),
            ({"user": {"login": "rtp-llm-review-bot", "id": 72}}, 1),
            ({"author_association": "NONE"}, 1),
            ({"commit_id": "b" * 40}, 1),
            ({"body": valid["body"].replace("pr=42", "pr=43")}, 1),
            ({"body": "Withdrawn"}, 1),
            ({"state": "DISMISSED"}, 1),
            ({"submitted_at": "2026-12-10T01:59:59Z"}, 1),
        ):
            with self.subTest(changed=changed):
                list_reviews.side_effect = lambda repo, path, context, token: (
                    [{**valid, **changed}] if path.startswith("/pulls/") else []
                )
                with tempfile.NamedTemporaryFile(mode="r+") as env:
                    with patch.dict(os.environ, {"GITHUB_ENV": env.name}):
                        self.assertEqual(resolve_context(args), expected)
                    self.assertEqual(
                        env.read(), f"{AI_REVIEW_RECEIPT_ENV}=73\n" if expected == 0 else ""
                    )

        with patch("ci_gate.review.github_get_pages", return_value=[valid]):
            self.assertFalse(
                check_review_qualified(
                    "42", "alibaba/rtp-llm", AI_REVIEW_HEAD, "tok", "LLLLKKKK"
                )
            )

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_bot_receipt_keeps_the_human_veto_and_main_target(self, get_pr, list_reviews):
        pr = ai_ci_pr()
        get_pr.side_effect = lambda repo, path, context, token: (
            pr if path.startswith("/pulls/") else {"created_at": "2026-12-10T02:00:00Z"}
        )
        args = self._base_args(
            repository="alibaba/rtp-llm", event_head_sha=AI_REVIEW_HEAD, run_id="456"
        )
        veto = {
            "id": 74,
            "user": {"login": "maintainer", "id": 110, "type": "User"},
            "author_association": "MEMBER",
            "state": "CHANGES_REQUESTED",
            "commit_id": AI_REVIEW_HEAD,
        }
        list_reviews.return_value = [ai_ci_review(), veto]
        self.assertEqual(resolve_context(args), 1)
        pr["base"]["ref"] = "release"
        list_reviews.side_effect = lambda repo, path, context, token: (
            [ai_ci_review()] if path.startswith("/pulls/") else []
        )
        self.assertEqual(resolve_context(args), 1)

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_no_review_returns_1(self, mock_get, mock_pages):
        """synchronize with no fresh review → exit 1 (FAILED check)."""
        mock_get.return_value = {
            "user": {"login": "author"},
            "head": {"sha": "aaa111", "repo": {"clone_url": "url"}},
            "state": "open",
        }
        mock_pages.return_value = []
        result = resolve_context(self._base_args())
        self.assertEqual(result, 1)

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_approved_review_returns_0(self, mock_get, mock_pages):
        """synchronize with a fresh APPROVED review → exit 0 (SUCCESS check)."""
        mock_get.return_value = {
            "user": {"login": "author"},
            "head": {"sha": "aaa111", "repo": {"clone_url": "url"}},
            "state": "open",
        }
        mock_pages.return_value = [
            {"id": 1, "user": {"login": "rev", "type": "User"},
             "state": "APPROVED", "commit_id": "aaa111", "body": "", "author_association": "MEMBER"}
        ]
        result = resolve_context(self._base_args())
        self.assertEqual(result, 0)

    @patch("ci_gate.review.check_review_qualified")
    @patch("ci_gate.review.github_get")
    def test_run_id_forwarded_for_pull_request(self, mock_get, mock_qualified):
        """pull_request runs are created at push time, so their id anchors comments."""
        mock_get.return_value = {
            "user": {"login": "author"},
            "head": {"sha": "aaa111", "repo": {"clone_url": "url"}},
            "state": "open",
        }
        mock_qualified.return_value = True
        resolve_context(self._base_args(run_id="999"))
        self.assertEqual(mock_qualified.call_args.args[-1], "999")

    @patch("ci_gate.review.check_review_qualified")
    @patch("ci_gate.review.github_get")
    def test_run_id_dropped_for_workflow_dispatch(self, mock_get, mock_qualified):
        """A dispatch run starts now, so it must not anchor LGTM comments."""
        mock_get.return_value = {
            "user": {"login": "author"},
            "head": {"sha": "aaa111", "repo": {"clone_url": "url"}},
            "state": "open",
        }
        mock_qualified.return_value = True
        resolve_context(self._base_args(
            event_name="workflow_dispatch", input_pr_number="42",
            input_head_sha="aaa111", run_id="999"))
        self.assertEqual(mock_qualified.call_args.args[-1], "")

    @patch("ci_gate.review.github_get")
    def test_head_changed_returns_1(self, mock_get):
        """synchronize but HEAD changed since event → exit 1."""
        mock_get.return_value = {
            "user": {"login": "author"},
            "head": {"sha": "bbb222", "repo": {"clone_url": "url"}},
            "state": "open",
        }
        result = resolve_context(self._base_args(event_head_sha="aaa111"))
        self.assertEqual(result, 1)

    @patch("ci_gate.review.github_get")
    def test_dispatch_closed_pr_returns_1(self, mock_get):
        """workflow_dispatch for a closed PR → exit 1."""
        mock_get.return_value = {
            "user": {"login": "author"},
            "head": {"sha": "aaa111", "repo": {"clone_url": "url"}},
            "state": "closed",
        }
        result = resolve_context(self._base_args(
            event_name="workflow_dispatch",
            input_pr_number="42",
            input_head_sha="aaa111",
        ))
        self.assertEqual(result, 1)

    @patch("ci_gate.review.github_get_pages")
    @patch("ci_gate.review.github_get")
    def test_dispatch_skip_review_returns_0(self, mock_get, mock_pages):
        """workflow_dispatch with skip_review_check=true → exit 0."""
        mock_get.return_value = {
            "user": {"login": "author"},
            "head": {"sha": "aaa111", "repo": {"clone_url": "url"}},
            "state": "open",
        }
        result = resolve_context(self._base_args(
            event_name="workflow_dispatch",
            input_pr_number="42",
            input_head_sha="aaa111",
            input_skip_review="true",
        ))
        self.assertEqual(result, 0)


# ---------------------------------------------------------------------------
# ci.pre_check_status (mocked)
# ---------------------------------------------------------------------------
class TestPreCheckStatus(unittest.TestCase):
    def _args(self, **overrides):
        defaults = {
            "commit_id": "abc123",
            "security": "secret",
            "repository": "repo",
            "pr_number": None,
            "max_attempts": 2,
            "sleep_interval": 0,
            "output_file": "",
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def _run_with_output(self, mock_status, status_response, **overrides):
        mock_status.return_value = status_response
        with tempfile.NamedTemporaryFile(mode="r+") as output:
            result = pre_check_status(self._args(output_file=output.name, **overrides))
            output.seek(0)
            return result, output.read()

    @patch("ci_gate.ci.retrieve_task_status")
    def test_done_returns_0(self, mock_status):
        result, output = self._run_with_output(mock_status, {"status": "SUCCESS", "commitId": "abc", "taskId": "1"})
        self.assertEqual(result, 0)
        self.assertIn("ci_action=done", output)

    @patch("ci_gate.ci.retrieve_task_status")
    @patch("ci_gate.ci_service.ci_service_request")
    def test_cached_ci_for_current_head_requires_its_internal_branch(
        self, mock_branch, mock_status
    ):
        mock_branch.return_value = {
            "success": False,
            "errorCode": "SYSTEM_NOT_FOUND_ERROR",
        }
        for status in ("SUCCESS", "RUNNING"):
            with self.subTest(status=status):
                result, output = self._run_with_output(
                    mock_status, {"status": status}, pr_number=42
                )
                self.assertEqual(result, 1)
                self.assertEqual(output, "ci_action=trigger\n")
                self.assertEqual(
                    mock_branch.call_args.args[0]["branchName"], "open_merge/42"
                )

    @patch("ci_gate.ci.retrieve_task_status")
    @patch("ci_gate.ci.get_branch_info")
    def test_reuses_ci_when_internal_branch_exists(self, mock_branch, mock_status):
        mock_branch.return_value = {"commit": {"id": "internal123"}}
        for status, action in (("SUCCESS", "done"), ("RUNNING", "wait")):
            with self.subTest(status=status):
                result, output = self._run_with_output(
                    mock_status, {"status": status}, pr_number=42
                )
                self.assertEqual(result, 0)
                self.assertEqual(output, "ci_action=%s\n" % action)

    @patch.dict(
        os.environ,
        {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_REF": "refs/pull/42/merge"},
    )
    @patch("ci_gate.ci.retrieve_task_status", return_value={"status": "SUCCESS"})
    @patch("ci_gate.ci.get_branch_info", side_effect=BranchNotFoundError("Missing branch"))
    def test_rerun_of_old_native_workflow_uses_its_pr_ref(self, mock_branch, mock_status):
        with tempfile.NamedTemporaryFile(mode="r+") as output:
            args = ["pre-check-status", "abc123", "fixture", "repo"]
            self.assertEqual(main([*args, "--output-file", output.name]), 1)
            self.assertEqual(output.read(), "ci_action=trigger\n")
        mock_branch.assert_called_once_with(
            "open_merge/42", "repo", "abc123", "fixture"
        )

    @patch("ci_gate.ci.retrieve_task_status")
    @patch("ci_gate.ci.get_branch_info")
    def test_branch_lookup_failure_cannot_reuse_cached_ci(self, mock_branch, mock_status):
        mock_branch.side_effect = GateError("Upstream unavailable")
        with self.assertRaises(GateError) as error:
            self._run_with_output(mock_status, {"status": "SUCCESS"}, pr_number=42)
        self.assertEqual(error.exception.exit_code, 2)

    @patch("ci_gate.ci.retrieve_task_status")
    def test_failed_returns_1(self, mock_status):
        result, output = self._run_with_output(mock_status, {"status": "FAILED", "commitId": "abc", "taskId": "1"})
        self.assertEqual(result, 1)
        self.assertIn("ci_action=trigger", output)

    @patch("ci_gate.ci.retrieve_task_status")
    def test_network_error_retry(self, mock_status):
        mock_status.side_effect = [
            GateError("Network error"),
            {"status": "SUCCESS", "commitId": "abc", "taskId": "1"},
        ]
        with tempfile.NamedTemporaryFile(mode="r+") as output:
            result = pre_check_status(self._args(output_file=output.name))
            output.seek(0)
            self.assertEqual(result, 0)
            self.assertIn("ci_action=done", output.read())
            self.assertEqual(mock_status.call_count, 2)

    @patch("ci_gate.ci.time.sleep")
    @patch("ci_gate.ci.retrieve_task_status")
    def test_running_returns_wait_action(self, mock_status, mock_sleep):
        mock_status.return_value = {"status": "RUNNING", "commitId": "abc", "taskId": "1"}
        with tempfile.NamedTemporaryFile(mode="r+") as output:
            result = pre_check_status(self._args(output_file=output.name))
            output.seek(0)
            self.assertEqual(result, 0)
            self.assertIn("ci_action=wait", output.read())

    @patch("ci_gate.ci.time.sleep")
    @patch("ci_gate.ci.retrieve_task_status")
    def test_pending_returns_trigger_action(self, mock_status, mock_sleep):
        mock_status.return_value = {"status": "PENDING", "commitId": "abc", "taskId": "1"}
        with tempfile.NamedTemporaryFile(mode="r+") as output:
            result = pre_check_status(self._args(output_file=output.name))
            output.seek(0)
            self.assertEqual(result, 1)
            self.assertIn("ci_action=trigger", output.read())


# ---------------------------------------------------------------------------
# ci.wait_status (mocked)
# ---------------------------------------------------------------------------
class TestWaitStatus(unittest.TestCase):
    def _args(self, **overrides):
        defaults = {
            "commit_id": "abc123",
            "security": "secret",
            "repository": "repo",
            "max_wait_time": 9999,
            "max_wait_pending_time": 9999,
            "max_wait_running_time": 9999,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("ci_gate.ci.time.sleep")
    @patch("ci_gate.ci.retrieve_task_status")
    def test_pending_then_done(self, mock_status, mock_sleep):
        mock_status.side_effect = [
            {"status": "PENDING", "commitId": "abc", "taskId": "1"},
            {"status": "RUNNING", "commitId": "abc", "taskId": "1"},
            {"status": "SUCCESS", "commitId": "abc", "taskId": "1"},
        ]
        result = wait_status(self._args())
        self.assertEqual(result, 0)

    @patch("ci_gate.ci.time.sleep")
    @patch("ci_gate.ci.retrieve_task_status")
    def test_failed_exits_early(self, mock_status, mock_sleep):
        mock_status.return_value = {"status": "FAILED", "commitId": "abc", "taskId": "1"}
        result = wait_status(self._args())
        self.assertEqual(result, 1)
        self.assertEqual(mock_status.call_count, 1)


# ---------------------------------------------------------------------------
# ci.trigger_ci (mocked)
# ---------------------------------------------------------------------------
class TestTriggerCi(unittest.TestCase):
    def _args(self, **overrides):
        defaults = {
            "commit_id": "abc123",
            "security": "secret",
            "github_source_repo": "https://github.com/org/repo.git",
            "github_pr_id": "42",
            "github_run_id": "100",
            "repository": "org/repo",
            "verify_main_pr": False,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("ci_gate.ci.ci_service_request")
    @patch("ci_gate.ci.get_branch_info")
    def test_branch_info_failure_raises(self, mock_branch, mock_ci):
        mock_branch.side_effect = GateError("Network error")
        with self.assertRaises(GateError):
            trigger_ci(self._args())

    @patch("ci_gate.ci.ci_service_request")
    @patch("ci_gate.ci.get_branch_info")
    def test_non_dict_response_raises(self, mock_branch, mock_ci):
        mock_branch.return_value = {"commit": {"id": "internal123"}}
        mock_ci.return_value = "OK"
        with self.assertRaises(GateError):
            trigger_ci(self._args())

    @patch("ci_gate.ci.ci_service_request")
    @patch("ci_gate.ci.get_branch_info")
    def test_success_response(self, mock_branch, mock_ci):
        mock_branch.return_value = {"commit": {"id": "internal123"}}
        mock_ci.return_value = {"success": True, "status": "CREATED"}
        result = trigger_ci(self._args())
        self.assertEqual(result, 0)

    @patch("ci_gate.ci.ci_service_request")
    @patch("ci_gate.ci.get_branch_info")
    def test_missing_branch_is_provisioned_by_the_existing_ci_service(
        self, mock_branch, mock_ci
    ):
        mock_branch.side_effect = BranchNotFoundError("Missing branch")
        mock_ci.return_value = {"success": True, "status": "CREATED"}
        result = trigger_ci(self._args())
        self.assertEqual(result, 0)
        mock_ci.assert_called_once()
        payload = mock_ci.call_args.args[0]
        self.assertEqual(payload["type"], "CREATE-TASK")
        self.assertEqual(payload["currentInternalCommitId"], "UNKNOWN")
        self.assertEqual(
            payload["newBranch"],
            {"name": "open_merge/42", "ref": "main-internal", "head": "UNKNOWN"},
        )
        self.assertEqual(payload["params"]["github_commit"], "abc123")

    @patch.dict(os.environ, {"GITHUB_TOKEN": "fixture"})
    @patch("ci_gate.ci.ci_service_request")
    @patch("ci_gate.ci.get_branch_info")
    @patch("ci_gate.ci.github_get")
    def test_auto_trigger_checks_current_pr_after_branch_lookup(
        self, github, mock_branch, mock_ci
    ):
        mock_branch.side_effect = BranchNotFoundError("Missing branch")
        mock_ci.return_value = {"success": True, "status": "CREATED"}
        ready = {
            "state": "open",
            "draft": False,
            "base": {"ref": "main"},
            "head": {
                "sha": "abc123",
                "repo": {"clone_url": "https://github.com/org/repo.git"},
            },
            "mergeable": True,
        }
        for change in (
            {"state": "closed"},
            {"draft": True},
            {"base": {"ref": "release"}},
            {"head": {"sha": "newcommit"}},
            {"mergeable": False},
            {"mergeable": None},
        ):
            with self.subTest(change=change):
                github.return_value = {**ready, **change}
                with self.assertRaises(GateError):
                    trigger_ci(self._args(verify_main_pr=True))
                mock_ci.assert_not_called()

        github.return_value = ready
        self.assertEqual(trigger_ci(self._args(verify_main_pr=True)), 0)
        mock_ci.assert_called_once()

    @patch.dict(os.environ, {"GITHUB_TOKEN": "fixture", AI_REVIEW_RECEIPT_ENV: "73"})
    @patch("ci_gate.ci.ci_service_request")
    @patch("ci_gate.ci.get_branch_info", return_value={"commit": {"id": "internal123"}})
    @patch("ci_gate.ci.github_get")
    def test_auto_trigger_rechecks_ci_receipt_before_creating_a_build(
        self, github, mock_branch, mock_ci
    ):
        args = self._args(commit_id=AI_REVIEW_HEAD, verify_main_pr=True)
        github.side_effect = [ai_ci_pr(), {**ai_ci_review(), "body": "Withdrawn"}]
        with self.assertRaises(GateError):
            trigger_ci(args)
        mock_ci.assert_not_called()

        github.side_effect = [ai_ci_pr(), ai_ci_review()]
        mock_ci.return_value = {"success": True}
        self.assertEqual(trigger_ci(args), 0)
        mock_ci.assert_called_once()

    @patch("ci_gate.ci.ci_service_request")
    @patch("ci_gate.ci.get_branch_info")
    def test_unknown_commit_raises(self, mock_branch, mock_ci):
        mock_branch.return_value = {"commit": {"id": None}}
        with self.assertRaises(GateError):
            trigger_ci(self._args())


# ---------------------------------------------------------------------------
# merge.trigger_merge (mocked)
# ---------------------------------------------------------------------------
class TestTriggerMerge(unittest.TestCase):
    def _args(self, **overrides):
        defaults = {
            "commit_id": "abc123",
            "security": "secret",
            "repository": "org/repo",
            "pr_id": "42",
            "author_email": "user@example.com",
            "author_name": "User",
            "merge_message": "merge commit",
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("ci_gate.merge.ci_service_request")
    def test_non_dict_response_raises(self, mock_ci):
        mock_ci.return_value = "OK"
        with self.assertRaises(GateError):
            trigger_merge(self._args())

    @patch("ci_gate.merge.ci_service_request")
    def test_success_response(self, mock_ci):
        mock_ci.return_value = {"success": True, "status": "CREATED"}
        result = trigger_merge(self._args())
        self.assertEqual(result, 0)


# ---------------------------------------------------------------------------
# merge.check_merge_conflicts (mocked)
# ---------------------------------------------------------------------------
class TestCheckMergeConflicts(unittest.TestCase):
    def _args(self, **overrides):
        defaults = {
            "pr_number": "42",
            "commit_id": "abc123",
            "repository": "repo",
            "github_token": "token",
            "max_retries": 2,
            "retry_interval": 0,
            "strict_mergeable": False,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("ci_gate.merge.github_get")
    def test_mergeable_true(self, mock_get):
        mock_get.side_effect = [
            {"mergeable": True},
            {"ahead_by": 0},
        ]
        result = check_merge_conflicts(self._args())
        self.assertEqual(result, 0)

    @patch("ci_gate.merge.github_get")
    def test_mergeable_false(self, mock_get):
        mock_get.return_value = {"mergeable": False}
        result = check_merge_conflicts(self._args())
        self.assertEqual(result, 1)

    @patch("ci_gate.merge.time.sleep")
    @patch("ci_gate.merge.github_get")
    def test_mergeable_null_retry_then_strict(self, mock_get, mock_sleep):
        mock_get.return_value = {"mergeable": None}
        result = check_merge_conflicts(self._args(strict_mergeable=True))
        self.assertEqual(result, 1)

    @patch("ci_gate.merge.time.sleep")
    @patch("ci_gate.merge.github_get")
    def test_mergeable_null_non_strict_proceeds(self, mock_get, mock_sleep):
        mock_get.side_effect = [
            {"mergeable": None},
            {"mergeable": None},
            {"ahead_by": 3},
        ]
        result = check_merge_conflicts(self._args())
        self.assertEqual(result, 0)


# ---------------------------------------------------------------------------
# merge.wait_merge (mocked)
# ---------------------------------------------------------------------------
class TestWaitMerge(unittest.TestCase):
    def _args(self, **overrides):
        defaults = {
            "commit_id": "abc123",
            "security": "secret",
            "repository": "repo",
            "max_wait_time": 9999,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("ci_gate.merge.time.sleep")
    @patch("ci_gate.merge.ci_service_request")
    def test_pending_then_success(self, mock_request, mock_sleep):
        mock_request.side_effect = [
            {"status": "PENDING"},
            {"status": {"success": True}},
        ]
        result = wait_merge(self._args())
        self.assertEqual(result, 0)

    @patch("ci_gate.merge.time.sleep")
    @patch("ci_gate.merge.ci_service_request")
    def test_failure_raises(self, mock_request, mock_sleep):
        mock_request.return_value = {"status": {"success": False}}
        with self.assertRaises(GateError):
            wait_merge(self._args())


if __name__ == "__main__":
    unittest.main()
