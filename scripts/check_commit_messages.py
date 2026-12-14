#!/usr/bin/env python3
"""檢查即將公開的 commit 訊息。

DenseX 是公開 repo：commit 訊息不帶私人工作階段資訊或本機絕對路徑（AGENTS.md 第 12 條、
docs/densex/rules/CODE_STYLE.md「公開 repo 的內容」）。這個腳本由 pre-push hook
（.githooks/pre-push）在推送前呼叫，CI 或人工覆核也可以指定範圍執行。

用法：
  python scripts/check_commit_messages.py                     # 不在任何遠端上的 commit
  python scripts/check_commit_messages.py --range origin/main..HEAD
  python scripts/check_commit_messages.py --range "HEAD --not --remotes=github"

離開碼：0 = 乾淨，1 = 至少一行違規，2 = git／用法錯誤。

只讀 git log 的輸出，不讀寫工作樹檔案，也不會改寫既有歷史。命中時只印 commit、
行號與違規規則，不重印訊息內容，避免終端紀錄又留一份私人資訊。
"""
import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 預設只檢查「還沒在任何遠端上的 commit」；遠端名稱不假設是 origin（本機可能是 github）。
DEFAULT_RANGE = "HEAD --not --remotes"
MAX_DETAIL_LINES = 40

# (原因, 樣式)：逐行比對整份訊息。
# trailer 只認「行首」的寫法（git trailer 本來就自成一行）；句子裡提到名稱不算洩漏，
# 但任何地方出現工作階段網址都算。
FORBIDDEN = [
    ("private session trailer", re.compile(r"^\s*Claude-Session\s*:", re.IGNORECASE)),
    ("private session URL", re.compile(
        r"(?:https?://)?(?:claude\.ai/(?:share|code|chat)/|chatgpt\.com/(?:share|c)/|chat\.openai\.com/(?:share|c)/)",
        re.IGNORECASE)),
    ("private workspace path", re.compile(r"(?i)\b[gd]:[\\/]+(?:InferenceReaserch|AgentCoding)\b")),
    # 任何磁碟機根目錄的絕對路徑（C:\Program Files\… 這種含空白的也要算；E:\build\out、D:/x）。
    ("absolute windows path", re.compile(r"(?i)\b[A-Z]:[\\/]+[^\s\\/]+(?:[\\/]|$)")),
    ("absolute windows path with spaces", re.compile(r"(?i)\b[A-Z]:[\\/][^\r\n\"'|<>]*\.[A-Za-z0-9]{1,6}\b")),
    # Linux／macOS 家目錄（/home/alice/x、/root/x、/Users/me/x）。
    ("posix home path", re.compile(r"(?i)(?:^|[\s\"'=(])/(?:home|root|Users)/[^\s/]+")),
    # WSL 掛載路徑（/mnt/g/…）；網址裡的 /mnt/d/ 不算（前面必須是空白、引號或行首）。
    ("WSL mount path", re.compile(r"(?i)(?:^|[\s\"'=( ])/mnt/[a-z]/")),
]


def git(args, repo):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                            encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def commits_in_range(repo, rev_range):
    """rev-list 表示法（例如 origin/main..HEAD）範圍內的 [(sha, 完整訊息)]。"""
    spec = shlex.split(rev_range)
    out = git(["log", "--format=%H%x1f%B%x1e", *spec], repo)
    commits = []
    for record in out.split("\x1e"):
        record = record.strip("\r\n")
        if not record:
            continue
        sha, _, message = record.partition("\x1f")
        commits.append((sha.strip(), message))
    return commits


def check_message(message):
    """同一個違規字串在同一個 commit 裡只報一次（合併訊息常把同一段 trailer 重複多次）。"""
    hits = []
    seen = set()
    for lineno, line in enumerate(message.splitlines(), 1):
        for reason, pattern in FORBIDDEN:
            if pattern.search(line):
                key = (reason, line.strip())
                if key not in seen:
                    seen.add(key)
                    hits.append((reason, lineno))
                break
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=str(ROOT))
    ap.add_argument("--range", default=DEFAULT_RANGE,
                    help=f"git rev-list 表示法（預設 {DEFAULT_RANGE!r}）")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    if not (repo / ".git").exists() and not (repo / ".git").is_file():
        print(f"[commit-msg] ERROR not a git work tree: {repo}", file=sys.stderr)
        return 2
    try:
        commits = commits_in_range(repo, args.range)
    except RuntimeError as exc:
        print(f"[commit-msg] ERROR {exc}", file=sys.stderr)
        return 2
    print(f"[commit-msg] range: {args.range} ({len(commits)} commit(s))")
    bad = 0
    shown = 0
    for sha, message in commits:
        for reason, lineno in check_message(message):
            bad += 1
            if shown < MAX_DETAIL_LINES:
                print(f"[commit-msg] BLOCK {sha[:12]} line {lineno}: {reason}")
                shown += 1
    if bad:
        if bad > shown:
            print(f"[commit-msg] ... {bad - shown} more violation(s) not shown")
        print(f"[commit-msg] BLOCK ({bad} violation(s)); "
              f"rewrite the message before pushing (do not rewrite published history)")
        return 1
    print("[commit-msg] PASS no private session metadata or local paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
