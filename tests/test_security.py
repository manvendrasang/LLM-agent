import json
import tempfile
import unittest
from pathlib import Path

from agent.security import AuditLog, Policy, PolicyError
from agent.tools import ToolError, Workspace


class PolicyTests(unittest.TestCase):
    def test_read_only_refuses_writes(self):
        with self.assertRaises(PolicyError) as caught:
            Policy(read_only=True).check_write("app.py")

        self.assertIn("read-only", str(caught.exception))

    def test_write_globs_limit_the_targets(self):
        policy = Policy(write_globs=("src/*.py",))

        policy.check_write("src/app.py")
        with self.assertRaises(PolicyError):
            policy.check_write("tests/test_app.py")

    def test_deny_globs_win_over_allow_globs(self):
        policy = Policy(write_globs=("**",), deny_globs=("*.key",))

        with self.assertRaises(PolicyError):
            policy.check_write("secret.key")

    def test_reads_can_be_denied(self):
        policy = Policy(deny_globs=(".env",))

        with self.assertRaises(PolicyError):
            policy.check_read(".env")
        policy.check_read("app.py")

    def test_read_only_allows_git_but_not_other_programs(self):
        policy = Policy(read_only=True)

        policy.check_command("git")
        with self.assertRaises(PolicyError):
            policy.check_command("python3")

    def test_extra_programs_are_allowed(self):
        policy = Policy(extra_programs=("pytest",))

        policy.check_command("pytest")

    def test_invalid_policies_are_rejected(self):
        for kwargs in (
            {"write_globs": "**"},
            {"write_globs": ("",)},
            {"read_only": "yes"},
            {"max_write_chars": 0},
        ):
            with self.assertRaises(ValueError):
                Policy(**kwargs)


class WorkspacePolicyTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        (self.root / "app.py").write_text("value = 1\n", encoding="utf-8")
        (self.root / "secret.key").write_text("private\n", encoding="utf-8")
        self.audit_path = self.root / "audit.jsonl"

    def test_a_read_only_workspace_refuses_writes(self):
        workspace = Workspace(self.root, policy=Policy(read_only=True))

        with self.assertRaises(ToolError) as caught:
            workspace.write_file("app.py", "value = 2\n")

        self.assertIn("read-only", str(caught.exception))
        self.assertEqual((self.root / "app.py").read_text(), "value = 1\n")

    def test_write_globs_are_enforced_through_the_tool_call(self):
        workspace = Workspace(
            self.root, policy=Policy(write_globs=("src/*.py",))
        )

        with self.assertRaises(ToolError):
            workspace.call("write_file", {"path": "app.py", "content": "x"})
        result = workspace.call(
            "write_file", {"path": "src/new.py", "content": "x = 1\n"}
        )

        self.assertTrue(result.ok)
        self.assertTrue((self.root / "src" / "new.py").is_file())

    def test_a_policy_can_add_a_program_to_the_allowlist(self):
        workspace = Workspace(self.root, policy=Policy(extra_programs=("true",)))

        self.assertTrue(workspace.call("run_command", {"command": "true"}).ok)
        with self.assertRaises(ToolError):
            workspace.call("run_command", {"command": "false"})

    def test_denied_reads_do_not_reach_the_file(self):
        workspace = Workspace(self.root, policy=Policy(deny_globs=("*.key",)))

        with self.assertRaises(ToolError):
            workspace.read_file("secret.key")

    def test_the_audit_log_records_calls_without_file_bodies(self):
        workspace = Workspace(self.root, audit=AuditLog(self.audit_path))

        workspace.call(
            "write_file", {"path": "app.py", "content": "SECRET-BODY\n"}
        )
        with self.assertRaises(ToolError):
            workspace.call("read_file", {"path": "missing.py"})

        lines = [
            json.loads(line)
            for line in self.audit_path.read_text().splitlines()
        ]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["tool"], "write_file")
        self.assertTrue(lines[0]["ok"])
        self.assertEqual(lines[0]["target"], "app.py")
        self.assertFalse(lines[1]["ok"])
        self.assertIn("detail", lines[1])
        self.assertNotIn("SECRET-BODY", self.audit_path.read_text())

    def test_a_refused_command_is_audited(self):
        workspace = Workspace(
            self.root,
            policy=Policy(read_only=True),
            audit=AuditLog(self.audit_path),
        )

        with self.assertRaises(ToolError):
            workspace.call("run_command", {"command": "python3 -c 'print(1)'"})

        entry = json.loads(self.audit_path.read_text().splitlines()[0])
        self.assertEqual(entry["tool"], "run_command")
        self.assertFalse(entry["ok"])

    def test_a_write_limit_from_the_policy_applies(self):
        workspace = Workspace(self.root, policy=Policy(max_write_chars=5))

        with self.assertRaises(ToolError):
            workspace.call("write_file", {"path": "big.py", "content": "0123456"})


if __name__ == "__main__":
    unittest.main()
