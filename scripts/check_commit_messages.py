#!/usr/bin/env python3
"""Check commit messages that are about to become public.

The DenseX repository is public: commit messages must not carry private session
metadata or private workspace paths (see AGENTS.md rule 12 and
docs/densex/rules/CODE_STYLE.md "內容"). This checker is wired into the pre-push
hook (.githooks/pre-push) so a violation is refused before it is published; CI or
a manual review can run it with an explicit range too.

usage:
  python scripts/check_commit_messages.py                     # commits not on origin
  python scripts/check_commit_messages.py --range origin/main..HEAD
  python scripts/check_commit_messages.py --range "HEAD --not --remotes=origin"

Exit codes: 0 = clean, 1 = at least one forbidden line, 2 = git/usage error.

Only metadata is inspected (git log output); no working-tree file is read or
written, and existing history is never rewritten.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 預設只檢查「還沒在任何遠端上的 commit」；遠端名稱不假設是 origin（本機可能是 github）。
DEFAULT_RANGE = "HEAD --not --remotes"
MAX_DETAIL_LINES = 40

# (reason, pattern) - matched per line of the full message, case-insensitive where it matters.
# The trailer is a line that *starts* with the token (git trailers live on their own line); a
# sentence that merely names the token is not a leak by itself, but a session URL anywhere is.
FORBIDDEN = [
    ("private session trailer", re.compile(r"^\s*Claude-Session\s*:", re.IGNORECASE)),
    ("private session URL", re.compile(
        r"(?:https?://)?(?:claude\.ai/(?:share|code|chat)/|chatgpt\.com/(?:share|c)/|chat\.openai\.com/(?:share|c)/)",
        re.IGNORECASE)),
    ("private workspace path", re.compile(r"(?i)\b[gd]:[\\/]+(?:InferenceReaserch|AgentCoding)\b")),
    ("user home path", re.compile(r"(?i)\b[cd]:[\\/]+Users[\\/]")),
    ("WSL mount path", re.compile(r"(?i)/mnt/[cdg]/")),
]


def git(args, repo):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                            encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def commits_in_range(repo, rev_range):
    """[(sha, full message)] for a rev-list expression such as origin/main..HEAD."""
    spec = rev_range.split()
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
                if key in seen:
                    continue
                seen.add(key)
                hits.append((reason, lineno, line.strip()[:160]))
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=str(ROOT))
    ap.add_argument("--range", default=DEFAULT_RANGE,
                    help=f"git rev-list expression (default: {DEFAULT_RANGE!r})")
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
        subject = message.splitlines()[0].strip() if message.strip() else "(no subject)"
        for reason, lineno, line in check_message(message):
            bad += 1
            if shown < MAX_DETAIL_LINES:
                print(f"[commit-msg] BLOCK {sha[:12]} {subject}: {reason} (line {lineno}): {line}")
                shown += 1
    if bad:
        if bad > shown:
            print(f"[commit-msg] ... {bad - shown} more forbidden line(s) not shown")
        print(f"[commit-msg] BLOCK ({bad} forbidden line(s)); "
              f"rewrite the message before pushing (do not rewrite published history)")
        return 1
    print("[commit-msg] PASS no private session metadata or local paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
