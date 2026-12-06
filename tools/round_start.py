#!/usr/bin/env python3
"""Round-start receipt: prove the rules file was read *this* round.

Why: an agent that reads the contract once and then relies on memory silently
drifts over long sessions.  This tool prints a short digest of the rule files
plus the round checklist; the agent must echo ``rules=<digest>`` in its reply.
A stale digest (file changed after reading) or a missing receipt is then
detectable by anyone re-running the tool.

Usage::

    python3 tools/round_start.py --round 3
    # -> [round 3] rules=1a2b3c4d prompt=/path/PROMPT.md goal=/path/GOAL.md
    #    checklist: 11 items ...
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

DEFAULT_PROMPT = Path(__file__).resolve().parents[2] / "PROMPT.md"
DEFAULT_GOAL = Path(__file__).resolve().parents[2] / "GOAL.md"


def digest(*paths: Path) -> str:
    sha = hashlib.sha256()
    for path in paths:
        sha.update(path.read_bytes())
    return sha.hexdigest()[:8]


def checklist(prompt: Path) -> list[str]:
    text = prompt.read_text(encoding="utf-8")
    return [m.strip() for m in re.findall(r"- \[ \] (.+)", text)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", type=int, default=0, help="current round number (for the label)")
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--goal", type=Path, default=DEFAULT_GOAL)
    parser.add_argument("--quiet", action="store_true", help="print only the receipt line")
    args = parser.parse_args(argv)

    for path in (args.prompt, args.goal):
        if not path.is_file():
            print(f"missing rule file: {path}", file=sys.stderr)
            return 1

    code = digest(args.prompt, args.goal)
    print(f"[round {args.round}] rules={code} prompt={args.prompt} goal={args.goal}")
    if not args.quiet:
        items = checklist(args.prompt)
        print(f"checklist: {len(items)} items (echo the verdicts, not the text)")
        for index, item in enumerate(items, 1):
            print(f"  {index}. {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
