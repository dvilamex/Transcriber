#!/usr/bin/env python3
"""Compare state/seen.json before and after a box run and print a JSON summary.

``local/digested.json`` remembers which transcripts the digest assistant has
already turned into a digest. Mark them after the digest is sent:

    python local/daily_summary.py --mark-digested VIDEO_ID [VIDEO_ID ...]
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

STAMP_WORD = re.compile(r"\[\d+:\d{2}:\d{2}\]")


def load(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _transcript_file(app: Path, video_id: str, record: dict) -> Path | None:
    root = app / "transcripts"
    relative = record.get("transcript_path")
    if relative:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    if not root.is_dir():
        return None
    matches = sorted(path for path in root.glob(f"**/*-{video_id}.md") if path.is_file())
    return matches[0] if matches else None


def _words(path: Path | None) -> int | None:
    if path is None or not path.is_file():
        return None
    body = path.read_text(encoding="utf-8").split("## Transcript", 1)[-1]
    return sum(1 for word in body.split() if not STAMP_WORD.fullmatch(word))


def _item(app: Path, video_id: str, record: dict) -> dict:
    path = _transcript_file(app, video_id, record)
    return {
        "video_id": video_id,
        "title": record.get("title"),
        "channel": record.get("channel"),
        "url": record.get("url"),
        "published": record.get("published"),
        "path": str(path) if path else None,
        "words": _words(path),
        "duration_seconds": record.get("duration_seconds"),
        "language": record.get("language"),
        "source": record.get("transcript_source"),
    }


def main(argv: list[str] | None = None, app: Path | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = app or Path(__file__).resolve().parent.parent
    state_path = root / "state" / "seen.json"
    ledger_path = root / "local" / "digested.json"
    ledger = load(ledger_path, {"digested": {}})
    ledger.setdefault("digested", {})
    if args and args[0] == "--mark-digested":
        now = datetime.now(timezone.utc).isoformat()
        for video_id in args[1:]:
            ledger["digested"][video_id] = now
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"marked_digested": args[1:]}))
        return 0

    before = load(Path(args[0]), {}).get("videos", {}) if args else {}
    exit_code = int(args[1]) if len(args) > 1 and args[1] not in {"", "None"} else None
    log_path = args[2] if len(args) > 2 else None
    after = load(state_path, {"videos": {}}).get("videos", {})
    done = {"transcribed", "summarized"}
    new: list[dict] = []
    failures: list[dict] = []
    pending: list[dict] = []
    abandoned: list[dict] = []
    undigested: list[dict] = []
    for video_id, record in after.items():
        previous = before.get(video_id) or {}
        status = record.get("status")
        if status in done and (
            previous.get("status") not in done or previous.get("updated_at") != record.get("updated_at")
        ):
            new.append(_item(root, video_id, record))
        if status == "failed":
            pending.append(
                {
                    "video_id": video_id,
                    "title": record.get("title"),
                    "channel": record.get("channel"),
                    "url": record.get("url"),
                    "attempts": record.get("attempts"),
                    "first_failed_at": record.get("first_failed_at"),
                    "error": record.get("error"),
                }
            )
            if previous.get("updated_at") != record.get("updated_at"):
                failures.append(
                    {
                        "video_id": video_id,
                        "title": record.get("title"),
                        "channel": record.get("channel"),
                        "url": record.get("url"),
                        "attempts": record.get("attempts"),
                        "error": record.get("error"),
                    }
                )
        if status == "abandoned" and previous.get("status") != "abandoned":
            abandoned.append(
                {
                    "video_id": video_id,
                    "title": record.get("title"),
                    "url": record.get("url"),
                    "error": record.get("error"),
                }
            )
        if status in done and video_id not in ledger["digested"]:
            undigested.append(_item(root, video_id, record))

    def published(item: dict) -> str:
        return item.get("published") or ""

    new.sort(key=published)
    undigested.sort(key=published)
    print(
        json.dumps(
            {
                "ran_at": datetime.now(timezone.utc).isoformat(),
                "exit_code": exit_code,
                "log": log_path,
                "new_transcripts": new,
                "failures_this_run": failures,
                "pending_retries": pending,
                "abandoned_this_run": abandoned,
                "ready_for_digest": undigested,
                "files": {
                    "state": str(state_path),
                    "covered_topics": str(root / "state" / "covered_topics.json"),
                    "digests_dir": str(root / "digests"),
                    "transcripts_dir": str(root / "transcripts"),
                    "digested_ledger": str(ledger_path),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
