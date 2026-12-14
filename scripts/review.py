"""Review the test-set drafts one document at a time (decision D-010).

Accepted documents are saved to data/testset/reviewed.jsonl straight away, so you can stop and
resume whenever you like. Notes for Claude go to data/testset/review_notes.md.

Usage:
    uv run python scripts/review.py              review every draft not yet accepted
    uv run python scripts/review.py --redo ID    review an accepted document again
"""

import argparse
import sys
from pathlib import Path

from veil.review import HELP, CommandError, edit, mark_list, render
from veil.testset import Doc, load, parse_drafts, save, validate

DRAFTS = Path("data/testset/drafts")
REVIEWED = Path("data/testset/reviewed.jsonl")
NOTES = Path("data/testset/review_notes.md")
CLEAR = "\033[2J\033[H"


def review_one(draft: Doc, position: str, accepted: list[Doc]) -> str:
    """Show one document until it is accepted, skipped or the user quits. Returns 'a', 's' or 'q'."""
    current, message = draft, ""
    while True:
        print(CLEAR + f"\033[1m{position}   {current.id}   ({current.kind})\033[0m   type ? for help\n")
        print("─" * 80)
        print(render(current))
        print("─" * 80)
        print(mark_list(current))
        problems = validate(current)
        if problems:
            print("\n\033[31mproblems (fix before accepting):\033[0m\n  " + "\n  ".join(problems))
        if message:
            print(f"\n{message}")
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return "q"
        message = ""
        cmd = line.split(" ", 1)[0]
        if cmd == "a":
            if problems:
                message = "\033[31mcan't accept yet: fix the problems above first\033[0m"
                continue
            others = [d for d in accepted if d.id != current.id]
            save(sorted(others + [current], key=lambda d: d.id), REVIEWED)
            accepted[:] = others + [current]
            return "a"
        if cmd in ("s", "q"):
            return cmd
        if cmd == "r":
            current, message = draft, "reset to the draft"
        elif cmd == "n":
            note = line[1:].strip()
            if note:
                with NOTES.open("a", encoding="utf-8") as f:
                    f.write(f"- [{current.id}] {note}\n")
                message = f"note saved to {NOTES}"
            else:
                message = "type the note after n, e.g.  n not sure the helpline counts as PHONE"
        elif cmd in ("?", "h", "help"):
            message = HELP
        elif line:
            try:
                current, message = edit(current, line)
                message = f"\033[32m{message}\033[0m"
            except CommandError as e:
                message = f"\033[31m{e}\033[0m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", metavar="ID", help="review an already-accepted document again")
    args = ap.parse_args()

    if Path("data/testset/test.jsonl").exists():
        sys.exit("The test set is frozen (data/testset/test.jsonl, decision D-012). "
                 "Reviewing is closed; changing the test set would make old and new scores incomparable.")

    drafts =[d for f in sorted(DRAFTS.glob("*.txt")) for d in parse_drafts(f.read_text(encoding="utf-8"))]
    accepted = load(REVIEWED) if REVIEWED.exists() else []
    done = {d.id for d in accepted}

    if args.redo:
        queue = [d for d in accepted if d.id == args.redo] or [d for d in drafts if d.id == args.redo]
        if not queue:
            sys.exit(f"no document with id {args.redo!r}")
    else:
        queue = [d for d in drafts if d.id not in done]

    if not queue:
        print(f"Nothing left to review: all {len(drafts)} drafts are accepted ({REVIEWED}).")
        return

    for n, draft in enumerate(queue, start=1):
        result = review_one(draft, f"[{n}/{len(queue)}]", accepted)
        if result == "q":
            break

    print(CLEAR + f"Accepted so far: {len(accepted)} of {len(drafts)} drafts, saved in {REVIEWED}.")
    left = len([d for d in drafts if d.id not in {a.id for a in accepted}])
    if left:
        print(f"{left} still to review. Run the same command again to continue.")


if __name__ == "__main__":
    main()
