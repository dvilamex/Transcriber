import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from transcriber.config import Channel, RuntimeEnv, Settings
from transcriber.frames import (
    FrameError,
    FrameJudgment,
    PixelFrame,
    choose_frames,
    collect_candidates,
    download_video,
    extract_video_frames,
    heuristic_judgment,
    scene_frames,
)
from transcriber.models import Segment, Video
from transcriber.pipeline import run_pipeline

NOW = datetime(2026, 11, 18, 15, 0, tzinfo=timezone.utc)


def _pixels(width, height, paint) -> bytes:
    buffer = bytearray(width * height * 3)
    for y in range(height):
        for x in range(width):
            red, green, blue = paint(x, y)
            index = (y * width + x) * 3
            buffer[index : index + 3] = bytes((red, green, blue))
    return bytes(buffer)


def _chart(phase: int = 0) -> PixelFrame:
    def paint(x, y):
        if (x + phase) % 5 == 0 or (y + phase) % 7 == 0:
            return (10, 10, 10)
        if phase > 10 and x > 20:
            return (20, 90, 160)
        return (245, 245, 245)

    return PixelFrame(float(phase), b"jpeg", _pixels(32, 32, paint))


def _skin() -> PixelFrame:
    def paint(x, y):
        if 8 <= x < 24 and 4 <= y < 26:
            return (214, 166, 132)
        return (28, 28, 32)

    return PixelFrame(50.0, b"jpeg", _pixels(32, 32, paint))


def test_heuristics_keep_charts_and_drop_talking_heads_and_duplicates():
    chart = _chart(0)
    copy = PixelFrame(8.0, b"jpeg", chart.pixels)
    skin = _skin()
    assert heuristic_judgment(chart).keep
    assert heuristic_judgment(chart).kind == "chart"
    assert heuristic_judgment(skin).keep is False
    assert heuristic_judgment(skin).kind == "talking_head"
    chosen = choose_frames([chart, copy, skin], RuntimeEnv(), max_frames=6)
    assert len(chosen) == 1
    assert chosen[0].timestamp == 0.0


def test_frame_cap_is_at_most_eight():
    frames = []
    for index in range(10):
        pattern = (0x9E3779B97F4A7C15 * (index + 1)) & ((1 << 64) - 1)

        def paint(x, y, pattern=pattern):
            block = (y // 4) * 8 + (x // 4)
            if pattern & (1 << (block % 64)):
                return (0, 0, 0)
            return (255, 255, 255)

        frames.append(PixelFrame(float(index * 10), b"jpeg", _pixels(32, 32, paint)))
    chosen = choose_frames(frames, RuntimeEnv(), max_frames=20)
    assert len(chosen) == 8


def test_vision_scores_override_heuristics():
    chart = _chart(0)
    skin = _skin()

    def vision(env, frames):
        return [
            FrameJudgment(True, 0.91, "Revenue chart for 2026", "chart"),
            FrameJudgment(False, 0.8, "Host on camera", "talking_head"),
        ]

    chosen = choose_frames(
        [chart, skin],
        RuntimeEnv(openai_api_key="test-key"),
        max_frames=6,
        vision=vision,
    )
    assert len(chosen) == 1
    assert chosen[0].caption == "Revenue chart for 2026"


def test_vision_failure_falls_back_to_heuristics(monkeypatch):
    def explode(provider, model, jpeg):
        raise RuntimeError("vision down")

    monkeypatch.setattr("transcriber.frames._vision_request", explode)
    chosen = choose_frames([_chart(0), _skin()], RuntimeEnv(openai_api_key="test-key"), max_frames=6)
    assert len(chosen) == 1
    assert chosen[0].kind == "chart"


def test_download_tries_the_next_player_client(tmp_path, monkeypatch):
    calls = []

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def download(self, urls):
            clients = (self.opts.get("extractor_args") or {}).get("youtube", {}).get("player_client")
            client = clients[0] if clients else "default"
            calls.append(client)
            if client != "android":
                raise RuntimeError("Sign in to confirm you're not a bot")
            Path(self.opts["outtmpl"].replace("%(ext)s", "mp4")).write_bytes(b"mp4")

    import yt_dlp

    seen = {}

    class Recording(FakeYDL):
        def __init__(self, opts):
            super().__init__(opts)
            seen["format"] = opts.get("format")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", Recording)
    path = download_video(
        "abcdefghijk",
        tmp_path,
        RuntimeEnv(youtube_player_clients=("default", "android")),
        height=480,
    )
    assert path.name == "abcdefghijk.mp4"
    assert calls == ["default", "android"]
    assert "bv*[height<=480]" in seen["format"]


def test_scene_detection_finds_a_cut(tmp_path):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        return
    video = tmp_path / "cut.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x90:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x90:d=1",
            "-filter_complex",
            "[0][1]concat=n=2:v=1:a=0",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    frames = scene_frames(video, tmp_path / "out", threshold=0.2, limit=8)
    assert len(frames) >= 1
    assert frames[-1].timestamp >= 0.5
    assert len(frames[0].pixels) == 32 * 32 * 3


def test_tv_range_clip_without_cuts_uses_seek_fallback(tmp_path):
    """YouTube 360p is limited-range yuv420p. A talk with no hard cut must still yield JPEGs."""
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        return
    video = tmp_path / "talk.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x335577:s=160x90:d=2:r=25,format=yuv420p",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            str(video),
        ],
        check=True,
    )
    scenes = scene_frames(video, tmp_path / "scene", threshold=0.3)
    assert scenes == []
    frames = collect_candidates(video, tmp_path / "work")
    assert frames
    assert all(frame.jpeg[:2] == b"\xff\xd8" for frame in frames)
    stamps = [frame.timestamp for frame in frames]
    assert max(stamps) > min(stamps)


def test_scene_detection_failure_returns_no_frames(tmp_path):
    bad = tmp_path / "not-a-video.mp4"
    bad.write_bytes(b"not a video")
    assert scene_frames(bad, tmp_path / "out") == []


def test_extract_writes_manifest_and_deletes_the_download(tmp_path, monkeypatch):
    video = Video(
        video_id="abcdefghijk",
        title="Cost curve",
        channel_name="20VC",
        channel_id="UCf0PBRjhf0rF8fWBIxTuoWA",
        handle="@20VC",
        url="https://www.youtube.com/watch?v=abcdefghijk",
        published=NOW,
    )
    transcript = tmp_path / "transcripts" / "20vc" / "2026-11-18-abcdefghijk.md"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("transcript", encoding="utf-8")
    holder = {}

    def fake_download(video_id, dest, env, *, height=480):
        path = dest / f"{video_id}.mp4"
        path.write_bytes(b"video-bytes")
        holder["dest"] = dest
        holder["path"] = path
        return path

    monkeypatch.setattr("transcriber.frames.download_video", fake_download)
    monkeypatch.setattr(
        "transcriber.frames.collect_candidates",
        lambda media, work: [_chart(0), _chart(0), _skin()],
    )
    manifest = extract_video_frames(video, RuntimeEnv(), transcript, max_frames=6, height=360)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["video_id"] == "abcdefghijk"
    assert len(data["frames"]) == 1
    assert data["frames"][0]["timestamp_label"] == "00:00:00"
    assert (manifest.parent / data["frames"][0]["file"]).is_file()
    assert manifest.parent.name == "2026-11-18-abcdefghijk.frames"
    assert not holder["path"].exists()
    assert not holder["dest"].exists()


def test_frame_failure_does_not_fail_the_transcript(tmp_path, monkeypatch):
    video = Video(
        video_id="abcdefghijk",
        title="Cost curve",
        channel_name="20VC",
        channel_id="UCxxxxxxxxxxxxxxxxxxxxxx",
        handle="",
        url="https://www.youtube.com/watch?v=abcdefghijk",
        published=NOW - timedelta(hours=1),
    )

    def fake_feed(name, channel_id, handle=""):
        return [video] if name == "20VC" else []

    def fake_transcript(video_id, env):
        from transcriber.models import TranscriptResult

        return TranscriptResult(
            segments=[Segment(0, 2, "Hello there from the lab.")],
            language_code="en",
            source="yt-dlp",
            duration_seconds=2,
        )

    monkeypatch.setattr("transcriber.pipeline.fetch_channel_videos", fake_feed)
    monkeypatch.setattr("transcriber.pipeline.fetch_transcript", fake_transcript)
    called = []

    def boom(*args, **kwargs):
        called.append(args)
        raise FrameError("Sign in to confirm you're not a bot")

    monkeypatch.setattr("transcriber.frames.extract_video_frames", boom)
    settings = Settings(
        channels=[Channel("20VC", "UCf0PBRjhf0rF8fWBIxTuoWA", True, "@20VC")],
        digests_dir=tmp_path / "digests",
        state_file=tmp_path / "state" / "seen.json",
        covered_topics_file=tmp_path / "state" / "covered_topics.json",
        lock_file=tmp_path / "state" / "transcriber.lock",
        transcripts_dir=tmp_path / "transcripts",
    )
    code = run_pipeline(settings, RuntimeEnv(), summarize=False, extract_frames=True)
    assert code == 0
    saved = next((tmp_path / "transcripts").rglob("*.md"))
    assert "Hello there from the lab." in saved.read_text(encoding="utf-8")
    state = json.loads(settings.state_file.read_text(encoding="utf-8"))
    assert state["videos"]["abcdefghijk"]["status"] == "transcribed"
    assert called
