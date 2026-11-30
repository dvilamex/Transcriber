import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from transcriber.cli import main
from transcriber.config import Channel, RuntimeEnv, Settings, load_config
from transcriber.models import Segment, Summary, Topic, TopicPoint, Video
from transcriber.pipeline import link_transcripts, run_pipeline
from transcriber.render import video_id_from_stem
from local.daily_summary import main as summary_main

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 11, 18, 15, 0, tzinfo=timezone.utc)
RAW = "Inference prices are falling quickly across every lab."


class _FixedDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return NOW.replace(tzinfo=None)
        return NOW.astimezone(tz)


def _settings(tmp_path, **overrides) -> Settings:
    values = dict(
        channels=[Channel("20VC", "UCf0PBRjhf0rF8fWBIxTuoWA", True, "@20VC")],
        digests_dir=tmp_path / "digests",
        state_file=tmp_path / "state" / "seen.json",
        covered_topics_file=tmp_path / "state" / "covered_topics.json",
        lock_file=tmp_path / "state" / "transcriber.lock",
        transcripts_dir=tmp_path / "transcripts",
        save_transcripts=False,
    )
    values.update(overrides)
    return Settings(**values)


def _video():
    return Video(
        video_id="abcdefghijk",
        title="Cost curve",
        channel_name="20VC",
        channel_id="UCf0PBRjhf0rF8fWBIxTuoWA",
        handle="@20VC",
        url="https://www.youtube.com/watch?v=abcdefghijk",
        published=NOW - timedelta(hours=2),
    )


def _patch(monkeypatch, fetches):
    def fake_feed(name, channel_id, handle=""):
        return [_video()] if name == "20VC" else []

    def fake_transcript(video_id, env):
        from transcriber.models import TranscriptResult

        fetches.append(video_id)
        return TranscriptResult(
            segments=[Segment(12, 4, RAW)],
            language_code="en",
            source="youtube-transcript-api",
            duration_seconds=30,
        )

    def fake_summary(segments, *, title, channel, client, chunk_chars, chunk_overlap):
        assert segments[0].text == RAW
        return Summary(
            tldr="Inference prices are falling quickly",
            topics=[Topic("inference costs", [TopicPoint("Inference prices are falling quickly", [])])],
        )

    monkeypatch.setattr("transcriber.pipeline.fetch_channel_videos", fake_feed)
    monkeypatch.setattr("transcriber.pipeline.fetch_transcript", fake_transcript)
    monkeypatch.setattr("transcriber.pipeline.build_llm", lambda env: object())
    monkeypatch.setattr("transcriber.pipeline.summarize_transcript", fake_summary)
    monkeypatch.setattr("transcriber.pipeline.datetime", _FixedDateTime)


def test_default_config_does_not_save_transcripts():
    settings = load_config(ROOT / "config.yaml")
    assert settings.save_transcripts is False
    assert settings.extract_frames is False
    assert settings.transcripts_dir.name == "transcripts"


def test_save_flag_writes_a_gitignored_transcript_and_reread_skips_fetch(tmp_path, monkeypatch):
    fetches = []
    _patch(monkeypatch, fetches)
    settings = _settings(tmp_path, save_transcripts=True)
    assert run_pipeline(settings, RuntimeEnv(), summarize=False, save_transcripts=True) == 0
    saved = next((tmp_path / "transcripts").rglob("*.md"))
    text = saved.read_text(encoding="utf-8")
    assert saved.relative_to(tmp_path).as_posix() == "transcripts/20vc/2026-11-18-abcdefghijk.md"
    assert "## Transcript" in text
    assert RAW in text
    assert "Summary skipped (--no-summarize)." in text
    state = json.loads(settings.state_file.read_text(encoding="utf-8"))
    record = state["videos"]["abcdefghijk"]
    assert record["status"] == "transcribed"
    assert record["transcript_path"] == "20vc/2026-11-18-abcdefghijk.md"
    assert RAW not in json.dumps(state)
    digest = next((tmp_path / "digests").glob("*.md")).read_text(encoding="utf-8")
    assert RAW not in digest

    assert run_pipeline(settings, RuntimeEnv(openai_api_key="test"), summarize=True, save_transcripts=True) == 0
    assert fetches == ["abcdefghijk"]
    state = json.loads(settings.state_file.read_text(encoding="utf-8"))
    assert state["videos"]["abcdefghijk"]["status"] == "summarized"
    assert RAW in saved.read_text(encoding="utf-8")


def test_link_transcripts_restores_hyphenated_ids(tmp_path):
    settings = _settings(tmp_path)
    folder = settings.transcripts_dir / "ai-engineer"
    folder.mkdir(parents=True)
    name = "2026-11-30-6zJIyE-Wy_8.md"
    (folder / name).write_text("# saved\n", encoding="utf-8")
    assert video_id_from_stem(Path(name).stem) == "6zJIyE-Wy_8"
    settings.state_file.parent.mkdir(parents=True)
    settings.state_file.write_text(
        json.dumps(
            {
                "version": 1,
                "videos": {
                    "6zJIyE-Wy_8": {"status": "transcribed", "title": "Cost"},
                },
            }
        ),
        encoding="utf-8",
    )
    assert link_transcripts(settings) == 0
    state = json.loads(settings.state_file.read_text(encoding="utf-8"))
    assert state["videos"]["6zJIyE-Wy_8"]["transcript_path"] == f"ai-engineer/{name}"


def test_no_summarize_leaves_an_existing_digest_unchanged(tmp_path, monkeypatch):
    fetches = []
    _patch(monkeypatch, fetches)
    settings = _settings(tmp_path)
    settings.digests_dir.mkdir(parents=True)
    digest = settings.digests_dir / "2026-11-18.md"
    original = (
        "# Digest — 2026-11-18\n\n"
        "**Overview:** already written by the assistant.\n\n"
        "## Videos\n\n"
        "- [Cost curve](https://www.youtube.com/watch?v=abcdefghijk) · 20VC\n"
    )
    digest.write_text(original, encoding="utf-8")
    assert run_pipeline(settings, RuntimeEnv(), summarize=False) == 0
    assert digest.read_text(encoding="utf-8") == original


def test_cli_flags_are_optional(monkeypatch):
    seen = {}

    def fake_run(settings, env, **kwargs):
        seen.update(kwargs)
        return 0

    monkeypatch.setattr("transcriber.cli.run_pipeline", fake_run)
    assert main(["--config", str(ROOT / "config.yaml"), "run", "--no-summarize"]) == 0
    assert seen["summarize"] is False
    assert seen["save_transcripts"] is None
    assert seen["extract_frames"] is None
    assert main(
        ["--config", str(ROOT / "config.yaml"), "run", "--save-transcripts", "--frames", "--limit", "2"]
    ) == 0
    assert seen["save_transcripts"] is True
    assert seen["extract_frames"] is True
    assert seen["limit"] == 2


def test_gitignore_and_box_script():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "transcripts/" in ignore
    assert "digests/*.pdf" in ignore
    assert "local/digested.json" in ignore
    script = (ROOT / "run_daily.sh").read_text(encoding="utf-8")
    assert "--no-summarize" in script
    assert "--save-transcripts" in script
    assert "local/daily_summary.py" in script
    workflow = (ROOT / ".github" / "workflows" / "transcriber.yml").read_text(encoding="utf-8")
    assert "--save-transcripts" not in workflow
    assert "git add digests state" in workflow


def test_daily_summary_lists_ready_transcripts_and_marks_them(tmp_path):
    app = tmp_path
    (app / "state").mkdir()
    (app / "transcripts" / "20vc").mkdir(parents=True)
    transcript = app / "transcripts" / "20vc" / "2026-11-18-abcdefghijk.md"
    transcript.write_text("## Transcript\n\n[00:00:01] Hello there from the show\n", encoding="utf-8")
    (app / "state" / "seen.json").write_text(
        json.dumps(
            {
                "videos": {
                    "abcdefghijk": {
                        "status": "transcribed",
                        "title": "Cost curve",
                        "channel": "20VC",
                        "url": "https://www.youtube.com/watch?v=abcdefghijk",
                        "published": "2026-11-18T13:00:00+00:00",
                        "transcript_path": "20vc/2026-11-18-abcdefghijk.md",
                        "updated_at": "2026-11-18T15:00:00+00:00",
                        "duration_seconds": 30,
                        "language": "en",
                        "transcript_source": "yt-dlp:android",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    before = app / "before.json"
    before.write_text('{"videos":{}}', encoding="utf-8")
    from io import StringIO
    import sys

    buffer = StringIO()
    previous = sys.stdout
    sys.stdout = buffer
    try:
        assert summary_main([str(before), "1", "log.txt"], app=app) == 0
    finally:
        sys.stdout = previous
    payload = json.loads(buffer.getvalue())
    assert payload["exit_code"] == 1
    assert payload["new_transcripts"][0]["path"] == str(transcript)
    assert payload["new_transcripts"][0]["words"] == 5
    assert payload["ready_for_digest"][0]["video_id"] == "abcdefghijk"
    assert summary_main(["--mark-digested", "abcdefghijk"], app=app) == 0
    marked = json.loads((app / "local" / "digested.json").read_text(encoding="utf-8"))
    assert "abcdefghijk" in marked["digested"]
