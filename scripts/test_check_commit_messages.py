#!/usr/bin/env python3
"""scripts/check_commit_messages.py 的測試（暫存 git repo，CPU only）。

驗證：乾淨訊息放行、`Claude-Session:` trailer／私人工作階段網址／本機絕對路徑（含
Windows 磁碟路徑、WSL 掛載路徑、JSON 雙反斜線）擋下、範圍外的舊 commit 不影響，以及
非 git 目錄回傳 2。
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check_commit_messages.py"
HOOK = SCRIPT.parents[1] / ".githooks" / "pre-push"


def run(repo, *args):
    return subprocess.run([sys.executable, "-I", "-X", "utf8", "-B", str(SCRIPT), "--repo", str(repo), *args],
                          capture_output=True, encoding="utf-8", errors="replace", timeout=120)


class CommitMessageTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.repo = Path(self.td.name)
        self.git("init", "-q")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "tester")

    def tearDown(self):
        self.td.cleanup()

    def git(self, *args):
        result = subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True,
                                encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def commit(self, message):
        (self.repo / "a.txt").write_text(message, encoding="utf-8")
        self.git("add", "a.txt")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD").strip()

    def test_clean_message_passes(self):
        self.commit("engine: add a switch\n\nWhy: 3% faster on sm86 at 4K depth.")
        p = run(self.repo, "--range", "HEAD")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("PASS", p.stdout)

    def test_session_trailer_blocks(self):
        sha = self.commit("engine: x\n\nClaude-Session: https://claude.ai/code/session_abc")
        p = run(self.repo, "--range", "HEAD")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("private session trailer", p.stdout)
        self.assertIn(sha[:12], p.stdout)
        # 診斷不重印訊息內容，避免日誌又留一份私人資訊。
        self.assertNotIn("session_abc", p.stdout)

    def test_session_url_without_trailer_blocks(self):
        self.commit("engine: y\n\nContext: https://chatgpt.com/share/abc-123")
        p = run(self.repo, "--range", "HEAD")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("private session URL", p.stdout)
        self.assertNotIn("chatgpt.com", p.stdout)

    def test_local_paths_block(self):
        cases = {
            "bench: note D:\\AgentCoding\\DenseX\\bench": "private workspace path",
            "bench: note G:\\InferenceReaserch\\.tmp": "private workspace path",
            "bench: home C:\\Users\\tiger\\.cache": "absolute windows path",
            "bench: wsl /mnt/g/InferenceReaserch": "WSL mount path",
            "bench: other drive E:\\build\\out": "absolute windows path",
            "bench: forward slashes D:/work/file.txt": "absolute windows path",
            "bench: spaced C:\\Program Files\\Product\\file.exe": "absolute windows path",
            "bench: linux home /home/alice/project/x": "posix home path",
            "bench: mac home /Users/me/x": "posix home path",
        }
        for message, reason in cases.items():
            with self.subTest(message=message):
                (self.repo / "a.txt").write_text(message, encoding="utf-8")
                self.git("add", "a.txt")
                self.git("commit", "-q", "-m", message)
                p = run(self.repo, "--range", "HEAD")
                self.assertEqual(p.returncode, 1, p.stdout)
                self.assertIn(reason, p.stdout)

    def test_urls_are_not_mistaken_for_local_paths(self):
        """ssh:// 與網址裡的 /home/、/mnt/ 不是本機絕對路徑。"""
        self.commit("bench: fetch from ssh://git@example.com/home/project and https://example.com/a/b")
        p = run(self.repo, "--range", "HEAD")
        self.assertEqual(p.returncode, 0, p.stdout)
        self.commit("bench: docs link https://example.com/mnt/d/share/doc")
        p = run(self.repo, "--range", "HEAD")
        self.assertEqual(p.returncode, 0, p.stdout)

    def test_range_with_quoted_remote_name_containing_space(self):
        """目的遠端名（或 URL）含空白時，--remotes=… 不能被子字串拆分或當成錯參數。"""
        self.commit("engine: clean base")
        self.commit("engine: second clean")
        p = run(self.repo, "--range", 'HEAD --not --remotes="/tmp/some repo"')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("commit(s)", p.stdout)

    def test_mentioning_the_trailer_name_is_not_a_leak(self):
        """句子裡提到這個 trailer 名稱（沒有 URL、不是獨立 trailer 列）不算違規。"""
        self.commit("docs: explain why the private session trailer is forbidden\n\n"
                    "The rule names the Claude-Session line; do not add one to a commit.")
        p = run(self.repo, "--range", "HEAD")
        self.assertEqual(p.returncode, 0, p.stdout)

    def test_range_limits_what_is_checked(self):
        bad = self.commit("engine: x\n\nClaude-Session: https://claude.ai/code/session_bad")
        self.commit("engine: clean follow-up")
        self.assertEqual(run(self.repo, "--range", "HEAD~1..HEAD").returncode, 0)
        p = run(self.repo, "--range", "HEAD~1")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn(bad[:12], p.stdout)

    def test_not_a_repo_returns_2(self):
        outside = Path(self.td.name) / "plain"
        outside.mkdir()
        p = run(outside, "--range", "HEAD")
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)

    def test_hook_scans_commits_first_published_to_the_destination_remote(self):
        """新分支只看目的遠端：在某個私人遠端出現過的 commit，第一次推公開遠端時仍要檢查。"""
        import shutil

        td = Path(self.td.name)
        pub, priv = td / "pub.git", td / "priv.git"
        for bare in (pub, priv):
            subprocess.run(["git", "init", "--bare", "-q", str(bare)], capture_output=True)
        self.git("checkout", "-q", "-b", "main")
        self.commit("engine: clean base")
        self.git("remote", "add", "priv", str(priv))
        self.git("remote", "add", "pub", str(pub))
        self.git("push", "-q", "priv", "main")
        self.commit("engine: private branch only\n\nClaude-Session: https://claude.ai/code/session_x")
        self.git("push", "-q", "priv", "main")
        (self.repo / "scripts").mkdir()
        shutil.copyfile(SCRIPT, self.repo / "scripts" / SCRIPT.name)
        (self.repo / ".githooks").mkdir()
        shutil.copyfile(HOOK, self.repo / ".githooks" / HOOK.name)
        self.git("config", "core.hooksPath", ".githooks")
        p = subprocess.run(["git", "-C", str(self.repo), "push", "pub", "main"],
                           capture_output=True, encoding="utf-8", errors="replace", timeout=120)
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("private session trailer", out)
        self.assertNotIn("session_x", out)
    def test_hook_runs_existing_local_hook_without_checker(self):
        """舊 checkout 沒有 checker 時，既有的 pre-push.local 仍必須被執行。"""
        sh = shutil.which("sh")
        if not sh:
            self.skipTest("sh not found")
        hooks = self.repo / ".githooks"
        hooks.mkdir()
        shutil.copyfile(HOOK, hooks / "pre-push")
        local = hooks / "pre-push.local"
        local.write_text("#!/bin/sh\necho LOCAL_HOOK_RAN\nexit 0\n", encoding="utf-8")
        os.chmod(local, 0o755)
        self.commit("engine: clean")
        sha = self.git("rev-parse", "HEAD").strip()
        p = subprocess.run([sh, str(hooks / "pre-push"), "origin"],
                           input=f"refs/heads/main {sha} refs/heads/main {'0' * 40}\n",
                           capture_output=True, encoding="utf-8", errors="replace", timeout=120,
                           cwd=str(self.repo))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("LOCAL_HOOK_RAN", p.stdout)
        self.assertIn("checker not found", p.stderr)

    def test_installer_refuses_conflicting_hooks(self):
        """pre-push 與 pre-push.local 同時存在且都不是本專案的版本時，安裝器不得覆蓋。"""
        if not shutil.which("pwsh"):
            self.skipTest("pwsh not found")
        hooks = self.repo / ".githooks"
        hooks.mkdir()
        shutil.copyfile(HOOK, hooks / "pre-push")
        dst = self.repo / ".git" / "hooks"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "pre-push").write_text("#!/bin/sh\necho CUSTOM_ONE\n", encoding="utf-8")
        (dst / "pre-push.local").write_text("#!/bin/sh\necho CUSTOM_TWO\n", encoding="utf-8")
        installer = SCRIPT.parent / "install_git_hooks.ps1"
        p = subprocess.run(["pwsh", "-NoProfile", "-File", str(installer), "-Repo", str(self.repo)],
                           capture_output=True, encoding="utf-8", errors="replace", timeout=120)
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("resolve manually", p.stdout + p.stderr)
        self.assertIn("CUSTOM_ONE", (dst / "pre-push").read_text(encoding="utf-8"))
        self.assertIn("CUSTOM_TWO", (dst / "pre-push.local").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
