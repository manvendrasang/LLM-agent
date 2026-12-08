import tempfile
import unittest
from pathlib import Path

from agent.tools import ToolError, Workspace, test_command_allowed


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        (self.root / "agent").mkdir()
        (self.root / "agent" / "chat.py").write_text(
            "def send():\n    return 1\n", encoding="utf-8"
        )
        (self.root / "README.md").write_text("# demo\n", encoding="utf-8")
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("secret\n", encoding="utf-8")
        self.workspace = Workspace(self.root)

    def test_read_file_numbers_lines(self):
        result = self.workspace.read_file("agent/chat.py")

        self.assertTrue(result.ok)
        self.assertIn("lines 1-2 of 2", result.output)
        self.assertIn("   1  def send():", result.output)
        self.assertIn("   2      return 1", result.output)

    def test_read_file_honours_a_window(self):
        result = self.workspace.read_file("agent/chat.py", start=2)

        self.assertIn("lines 2-2 of 2", result.output)
        self.assertNotIn("def send", result.output)

    def test_read_file_rejects_invalid_windows(self):
        with self.assertRaises(ToolError):
            self.workspace.read_file("agent/chat.py", start=0)
        with self.assertRaises(ToolError):
            self.workspace.read_file("agent/chat.py", start=2, end=1)

    def test_paths_cannot_escape_the_workspace(self):
        for path in ("../outside.txt", "/etc/passwd", "agent/../../outside.txt"):
            with self.subTest(path=path):
                with self.assertRaises(ToolError):
                    self.workspace.read_file(path)

    def test_symlink_escape_is_refused(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        secret = Path(outside.name) / "secret.txt"
        secret.write_text("nope", encoding="utf-8")
        (self.root / "link.txt").symlink_to(secret)

        with self.assertRaises(ToolError):
            self.workspace.read_file("link.txt")

    def test_missing_file_is_an_error(self):
        with self.assertRaises(ToolError):
            self.workspace.read_file("agent/nope.py")

    def test_write_creates_parents_and_reports(self):
        result = self.workspace.write_file("new/dir/file.py", "x = 1\n")

        self.assertTrue(result.ok)
        self.assertIn("created new/dir/file.py", result.output)
        self.assertEqual(
            (self.root / "new" / "dir" / "file.py").read_text(), "x = 1\n"
        )

    def test_write_refuses_paths_outside_the_workspace(self):
        with self.assertRaises(ToolError):
            self.workspace.write_file("../escape.txt", "x")

    def test_list_files_skips_generated_directories(self):
        result = self.workspace.list_files("**/*")

        self.assertIn("agent/chat.py", result.output)
        self.assertIn("README.md", result.output)
        self.assertNotIn(".git/config", result.output)

    def test_search_reports_path_line_and_text(self):
        result = self.workspace.search(r"def \w+", glob="**/*.py")

        self.assertIn("agent/chat.py:1: def send():", result.output)
        self.assertNotIn("README.md", result.output)

    def test_search_rejects_a_bad_pattern(self):
        with self.assertRaises(ToolError):
            self.workspace.search("[")

    def test_allowed_command_runs_in_the_workspace(self):
        result = self.workspace.run_command('python3 -c "print(6 * 7)"')

        self.assertTrue(result.ok)
        self.assertIn("42", result.output)

    def test_nonzero_exit_is_reported_not_raised(self):
        result = self.workspace.run_command('python3 -c "raise SystemExit(3)"')

        self.assertFalse(result.ok)
        self.assertIn("exit 3", result.output)

    def test_command_allowlist_blocks_other_programs(self):
        for command in ("rm -rf agent", "curl http://example.com", "sudo id"):
            with self.subTest(command=command):
                with self.assertRaises(ToolError):
                    self.workspace.run_command(command)

    def test_git_and_make_subcommands_are_restricted(self):
        for command in ("git push origin master", "make clean", "make -f x"):
            with self.subTest(command=command):
                with self.assertRaises(ToolError):
                    self.workspace.run_command(command)

    def test_test_runners_for_other_ecosystems_are_accepted(self):
        allowed = (
            "pytest -q",
            "python3 -m pytest -q",
            "npm test",
            "npm run test",
            "npm run test:unit",
            "yarn test",
            "pnpm test",
            "cargo test --lib",
            "cargo --color never test",
            "cargo check",
            "cargo clippy",
            "go test ./...",
            "go vet ./...",
            "node --test",
        )
        for command in allowed:
            with self.subTest(command=command):
                self.assertTrue(test_command_allowed(command.split()))

    def test_a_test_runner_outside_its_test_shape_is_refused(self):
        refused = (
            "npm install",
            "npm run build",
            "npm publish",
            "cargo fmt",
            "cargo publish",
            "go run ./cmd/app",
            "node script.js",
        )
        for command in refused:
            with self.subTest(command=command):
                self.assertFalse(test_command_allowed(command.split()))

    def test_the_workspace_still_refuses_a_runner_outside_its_test_shape(self):
        with self.assertRaises(ToolError):
            self.workspace.run_command("npm install")

    def test_command_timeout_is_an_error(self):
        with self.assertRaises(ToolError):
            self.workspace.run_command(
                'python3 -c "import time; time.sleep(5)"', timeout=0.2
            )

    def test_unknown_tool_and_unknown_arguments_are_errors(self):
        with self.assertRaises(ToolError):
            self.workspace.call("delete_everything", {})
        with self.assertRaises(ToolError):
            self.workspace.call("read_file", {"path": "README.md", "mode": "rb"})


if __name__ == "__main__":
    unittest.main()
