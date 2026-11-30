"""Still frames from the video itself, for the box digest.

Download a modest video-only file with the same yt-dlp player-client fallbacks
as caption fetching, pick candidate frames with ffmpeg scene detection (plus a
few seeks so a long video is not only sampled at the start), drop talking heads
and near-duplicates, and write the keepers next to the transcript. The download
is removed when the function returns. Failures raise FrameError; the pipeline
catches that and still keeps the transcript.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from transcriber.chunking import format_timestamp
from transcriber.config import RuntimeEnv
from transcriber.models import Video
from transcriber.summarize import parse_json_object
from transcriber.transcript import player_client_names, ytdlp_options

log = logging.getLogger("transcriber.frames")

SCENE_LIMIT = 80
VISION_LIMIT = 12
HASH_DISTANCE = 8
MIN_SCORE = 0.35


class FrameError(RuntimeError):
    pass


@dataclass
class FrameJudgment:
    keep: bool
    score: float
    caption: str
    kind: str


@dataclass
class PixelFrame:
    timestamp: float
    jpeg: bytes
    pixels: bytes
    width: int = 32
    height: int = 32
    ahash: int = field(init=False)

    def __post_init__(self) -> None:
        if self.width * self.height * 3 != len(self.pixels):
            raise FrameError(
                f"pixel buffer is {len(self.pixels)} bytes, expected {self.width * self.height * 3}"
            )
        self.ahash = average_hash(self.pixels, self.width, self.height)


@dataclass
class ChosenFrame:
    timestamp: float
    jpeg: bytes
    score: float
    caption: str
    kind: str


def clamp_max_frames(value: int) -> int:
    return max(1, min(8, int(value)))


def _luma(red: int, green: int, blue: int) -> float:
    return 0.299 * red + 0.587 * green + 0.114 * blue


def _is_skin(red: int, green: int, blue: int) -> bool:
    return (
        red > 95
        and green > 40
        and blue > 20
        and red > green
        and red > blue
        and (red - green) > 15
        and (max(red, green, blue) - min(red, green, blue)) > 15
    )


def average_hash(pixels: bytes, width: int, height: int, size: int = 8) -> int:
    averages: list[float] = []
    for block_y in range(size):
        y0 = block_y * height // size
        y1 = max(y0 + 1, (block_y + 1) * height // size)
        for block_x in range(size):
            x0 = block_x * width // size
            x1 = max(x0 + 1, (block_x + 1) * width // size)
            total = 0.0
            count = 0
            for y in range(y0, y1):
                row = y * width * 3
                for x in range(x0, x1):
                    index = row + x * 3
                    total += _luma(pixels[index], pixels[index + 1], pixels[index + 2])
                    count += 1
            averages.append(total / count)
    mean = sum(averages) / len(averages)
    bits = 0
    for index, value in enumerate(averages):
        if value >= mean:
            bits |= 1 << index
    return bits


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def frame_features(pixels: bytes, width: int, height: int) -> dict[str, float]:
    edges = 0
    comparisons = 0
    skin = 0
    center_skin = 0
    center_count = 0
    luma_values: list[float] = []
    x0, x1 = width // 4, (3 * width) // 4
    y0, y1 = height // 5, (4 * height) // 5
    for y in range(height):
        row = y * width * 3
        for x in range(width):
            index = row + x * 3
            red, green, blue = pixels[index], pixels[index + 1], pixels[index + 2]
            luma = _luma(red, green, blue)
            luma_values.append(luma)
            this_skin = _is_skin(red, green, blue)
            if this_skin:
                skin += 1
            in_center = x0 <= x < x1 and y0 <= y < y1
            if in_center:
                center_count += 1
                if this_skin:
                    center_skin += 1
            if x + 1 < width:
                other = index + 3
                delta = abs(luma - _luma(pixels[other], pixels[other + 1], pixels[other + 2]))
                comparisons += 1
                if delta > 28:
                    edges += 1
            if y + 1 < height:
                other = index + width * 3
                delta = abs(luma - _luma(pixels[other], pixels[other + 1], pixels[other + 2]))
                comparisons += 1
                if delta > 28:
                    edges += 1
    mean = sum(luma_values) / len(luma_values)
    variance = sum((value - mean) ** 2 for value in luma_values) / len(luma_values)
    return {
        "edge_density": edges / comparisons if comparisons else 0.0,
        "skin_ratio": skin / (width * height),
        "center_skin": center_skin / center_count if center_count else 0.0,
        "luma_stddev": variance**0.5,
    }


def heuristic_judgment(frame: PixelFrame) -> FrameJudgment:
    features = frame_features(frame.pixels, frame.width, frame.height)
    edge = features["edge_density"]
    center_skin = features["center_skin"]
    stddev = features["luma_stddev"]
    if edge < 0.04 and stddev < 12:
        return FrameJudgment(False, 0.05, "", "blank")
    if center_skin >= 0.28 and edge < 0.22:
        return FrameJudgment(False, 0.12, "", "talking_head")
    if edge >= 0.16 and center_skin < 0.18:
        score = min(0.95, 0.62 + min(edge, 0.3) * 0.6)
        return FrameJudgment(True, score, "Chart or graph", "chart")
    if edge >= 0.08 and center_skin < 0.2:
        score = min(0.9, 0.5 + edge)
        return FrameJudgment(True, score, "Slide or product UI", "slide")
    return FrameJudgment(False, 0.2, "", "other")


def _provider(env: RuntimeEnv) -> str:
    provider = env.llm_provider.lower().strip()
    if provider:
        return provider
    if env.openai_api_key:
        return "openai"
    if env.anthropic_api_key:
        return "anthropic"
    return ""


def vision_model_name(env: RuntimeEnv) -> str:
    if env.vision_model:
        return env.vision_model
    if env.llm_model:
        return env.llm_model
    if _provider(env) == "anthropic":
        return "claude-3-5-haiku-latest"
    return "gpt-4o-mini"


_VISION_PROMPT = (
    "You choose one frame from a tech, VC, or AI video for a written digest. "
    "Keep charts, graphs, slides, demos, product UIs, and other key visuals. "
    "Drop talking heads, audience shots, title cards that are only a face, and blurry frames. "
    "Respond with one JSON object and no other text: "
    '{"keep": true, "score": 0.0, "kind": "chart|slide|demo|ui|talking_head|other", '
    '"caption": "one short factual line"}'
)


def _vision_request(provider: str, model: str, jpeg: bytes) -> str:
    import base64

    encoded = base64.standard_b64encode(jpeg).decode("ascii")
    if provider == "openai":
        from openai import OpenAI

        response = OpenAI().chat.completions.create(
            model=model,
            temperature=0.2,
            max_tokens=200,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _VISION_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                    ],
                }
            ],
        )
        return response.choices[0].message.content or ""
    if provider == "anthropic":
        from anthropic import Anthropic

        response = Anthropic().messages.create(
            model=model,
            max_tokens=200,
            temperature=0.2,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": encoded},
                        },
                        {"type": "text", "text": _VISION_PROMPT},
                    ],
                }
            ],
        )
        parts = []
        for block in response.content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "\n".join(parts)
    raise FrameError(f"vision provider {provider or 'unset'} is not supported")


def _judgment_from_json(raw: str) -> FrameJudgment:
    data = parse_json_object(raw)
    kind = str(data.get("kind") or "other").strip() or "other"
    caption = " ".join(str(data.get("caption") or "").split())
    try:
        score = float(data.get("score") or 0)
    except (TypeError, ValueError):
        score = 0.0
    score = max(0.0, min(1.0, score))
    return FrameJudgment(bool(data.get("keep")), score, caption, kind)


def judge_with_vision(env: RuntimeEnv, frames: list[PixelFrame]) -> list[FrameJudgment] | None:
    """Score frames with the configured LLM. None means the caller should use heuristics."""
    if not frames or not env.has_llm():
        return None
    provider = _provider(env)
    model = vision_model_name(env)
    judgments: list[FrameJudgment] = []
    for frame in frames:
        try:
            raw = _vision_request(provider, model, frame.jpeg)
            judgments.append(_judgment_from_json(raw))
        except Exception as exc:
            log.warning("vision scoring failed, using heuristics: %s", exc)
            return None
    return judgments


def _evenly(frames: list[PixelFrame], limit: int) -> list[PixelFrame]:
    if len(frames) <= limit:
        return list(frames)
    if limit <= 1:
        return [frames[len(frames) // 2]]
    chosen = []
    last = -1
    for step in range(limit):
        index = round(step * (len(frames) - 1) / (limit - 1))
        if index == last:
            continue
        chosen.append(frames[index])
        last = index
    return chosen


def _dedupe_hashes(frames: list[PixelFrame], distance: int = HASH_DISTANCE) -> list[PixelFrame]:
    kept: list[PixelFrame] = []
    for frame in sorted(frames, key=lambda item: item.timestamp):
        if any(hamming(frame.ahash, previous.ahash) <= distance for previous in kept):
            continue
        kept.append(frame)
    return kept


def choose_frames(
    frames: list[PixelFrame],
    env: RuntimeEnv,
    *,
    max_frames: int = 6,
    vision=None,
) -> list[ChosenFrame]:
    """Pick at most ``max_frames`` stills worth showing. ``vision`` overrides the LLM call."""
    cap = clamp_max_frames(max_frames)
    unique = _dedupe_hashes(frames)
    shortlist = _evenly(unique, VISION_LIMIT)
    judgments: list[FrameJudgment] | None = None
    if shortlist and env.has_llm():
        judge = vision or judge_with_vision
        judgments = judge(env, shortlist)
    if judgments is None or len(judgments) != len(shortlist):
        judgments = [heuristic_judgment(frame) for frame in shortlist]
    ranked = sorted(
        zip(shortlist, judgments),
        key=lambda pair: (-pair[1].score, pair[0].timestamp),
    )
    chosen: list[ChosenFrame] = []
    kept_frames: list[PixelFrame] = []
    for frame, judgment in ranked:
        if not judgment.keep or judgment.score < MIN_SCORE:
            continue
        if any(hamming(frame.ahash, previous.ahash) <= HASH_DISTANCE for previous in kept_frames):
            continue
        kept_frames.append(frame)
        chosen.append(
            ChosenFrame(
                timestamp=frame.timestamp,
                jpeg=frame.jpeg,
                score=judgment.score,
                caption=judgment.caption,
                kind=judgment.kind,
            )
        )
        if len(chosen) >= cap:
            break
    return chosen


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise FrameError(f"ffmpeg timed out: {cmd[0]}") from exc
    except FileNotFoundError as exc:
        raise FrameError(f"{cmd[0]} is not installed") from exc


def media_duration(path: Path) -> float:
    proc = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(path),
        ],
        timeout=30,
    )
    try:
        return float((proc.stdout or "").strip())
    except ValueError:
        return 0.0


def _timestamps(stderr: str) -> list[float]:
    import re

    return [float(value) for value in re.findall(r"\bpts_time:([0-9]*\.?[0-9]+)", stderr or "")]


def _pixels(path: Path, size: int = 32) -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            f"scale={size}:{size}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        timeout=30,
        check=False,
    )
    data = proc.stdout
    if len(data) != size * size * 3:
        raise FrameError(f"could not read pixels from {path.name}")
    return data


def _frames_from_dir(directory: Path, timestamps: list[float]) -> list[PixelFrame]:
    files = sorted(directory.glob("*.jpg"))
    frames: list[PixelFrame] = []
    for index, path in enumerate(files):
        if index < len(timestamps):
            stamp = timestamps[index]
        elif timestamps:
            stamp = timestamps[-1] + index
        else:
            stamp = float(index)
        jpeg = path.read_bytes()
        if not jpeg:
            continue
        try:
            pixels = _pixels(path)
        except FrameError as exc:
            log.warning("skipping unreadable frame %s: %s", path.name, exc)
            continue
        frames.append(PixelFrame(stamp, jpeg, pixels))
    return frames


def _jpeg_encode_args() -> list[str]:
    """YouTube serves limited/TV-range YUV. MJPEG refuses that unless the frame is full-range."""
    return ["-pix_fmt", "yuvj420p", "-strict", "unofficial"]


def scene_frames(media: Path, dest: Path, *, threshold: float = 0.3, limit: int = SCENE_LIMIT) -> list[PixelFrame]:
    """Scene-change stills. Returns [] when ffmpeg fails or the talk has no hard cuts."""
    dest.mkdir(parents=True, exist_ok=True)
    try:
        proc = _run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "info",
                "-i",
                str(media),
                "-vf",
                f"select='gt(scene,{threshold})',scale='min(960,iw)':-2:out_range=full,format=yuvj420p,showinfo",
                "-fps_mode",
                "vfr",
                "-frames:v",
                str(limit),
                "-q:v",
                "3",
                *_jpeg_encode_args(),
                str(dest / "f_%03d.jpg"),
            ],
            timeout=900,
        )
    except FrameError as exc:
        log.warning("scene detection skipped: %s", exc)
        return []
    try:
        frames = _frames_from_dir(dest, _timestamps(proc.stderr))
    except FrameError as exc:
        log.warning("scene frames unreadable: %s", exc)
        return []
    if not frames and proc.returncode != 0:
        detail = " ".join((proc.stderr or "").split())[-300:]
        log.warning("scene detection produced no frames: %s", detail or "ffmpeg failed")
    return frames


def seek_frames(media: Path, dest: Path, duration: float, fractions: tuple[float, ...] = ()) -> list[PixelFrame]:
    dest.mkdir(parents=True, exist_ok=True)
    if not fractions:
        fractions = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)
    frames: list[PixelFrame] = []
    span = duration if duration > 0 else 1.0
    for index, fraction in enumerate(fractions):
        stamp = max(0.0, min(span - 0.05, span * fraction)) if span > 0.2 else 0.0
        target = dest / f"s_{index:02d}.jpg"
        proc = _run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{stamp:.3f}",
                "-i",
                str(media),
                "-frames:v",
                "1",
                "-vf",
                "scale=out_range=full,format=yuvj420p",
                "-q:v",
                "3",
                *_jpeg_encode_args(),
                "-update",
                "1",
                str(target),
            ],
            timeout=60,
        )
        if proc.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
            continue
        try:
            pixels = _pixels(target)
        except FrameError as exc:
            log.warning("skipping unreadable seek frame %s: %s", target.name, exc)
            continue
        frames.append(PixelFrame(stamp, target.read_bytes(), pixels))
    return frames


def collect_candidates(media: Path, work: Path) -> list[PixelFrame]:
    try:
        frames = scene_frames(media, work / "scene")
    except FrameError as exc:
        log.warning("scene detection skipped: %s", exc)
        frames = []
    duration = media_duration(media)
    if duration >= 30:
        frames.extend(seek_frames(media, work / "seek", duration))
    if not frames:
        frames = seek_frames(media, work / "fallback", max(duration, 1.0), fractions=(0.1, 0.5, 0.9))
    if not frames:
        raise FrameError("no frames decoded")
    frames.sort(key=lambda frame: frame.timestamp)
    thinned: list[PixelFrame] = []
    for frame in frames:
        if thinned and abs(frame.timestamp - thinned[-1].timestamp) < 1.5:
            continue
        thinned.append(frame)
    return thinned


def download_video(video_id: str, dest: Path, env: RuntimeEnv, *, height: int = 480) -> Path:
    """Video-only download. Tries each configured player client. Raises FrameError."""
    import yt_dlp

    url = f"https://www.youtube.com/watch?v={video_id}"
    errors: list[str] = []
    for client in player_client_names(env):
        label = client or "default"
        opts = ytdlp_options(env, client, skip_download=False)
        opts["outtmpl"] = str(dest / f"{video_id}.%(ext)s")
        opts["format"] = (
            f"bv*[height<={height}][ext=mp4]/"
            f"bv*[height<={height}]/"
            f"w[height<={height}]/"
            "worstvideo/worst"
        )
        opts["max_filesize"] = 200 * 1024 * 1024
        opts["nopart"] = True
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
        except Exception as exc:
            errors.append(f"{label}: {' '.join(str(exc).split())[:240]}")
            continue
        files = [path for path in dest.glob(f"{video_id}.*") if path.is_file() and path.suffix != ".part"]
        if not files:
            errors.append(f"{label}: no file")
            continue
        files.sort(key=lambda path: (path.suffix not in {".mp4", ".webm", ".mkv"}, -path.stat().st_size))
        return files[0]
    raise FrameError("; ".join(errors) or "download failed")


def write_frames(transcript_path: Path, video: Video, chosen: list[ChosenFrame]) -> Path:
    folder = transcript_path.with_suffix(".frames")
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, frame in enumerate(chosen, start=1):
        label = format_timestamp(frame.timestamp)
        name = f"{index:02d}-{label.replace(':', '')}.jpg"
        (folder / name).write_bytes(frame.jpeg)
        rows.append(
            {
                "file": name,
                "timestamp": round(frame.timestamp, 3),
                "timestamp_label": label,
                "caption": frame.caption,
                "score": round(frame.score, 4),
                "kind": frame.kind,
            }
        )
    manifest = {
        "video_id": video.video_id,
        "title": video.title,
        "channel": video.channel_name,
        "url": video.url,
        "frames": rows,
    }
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def extract_video_frames(
    video: Video,
    env: RuntimeEnv,
    transcript_path: Path,
    *,
    max_frames: int = 6,
    height: int = 480,
) -> Path:
    """Download, select, write frames beside ``transcript_path``, delete the video."""
    work = Path(tempfile.mkdtemp(prefix=f"tr-{video.video_id}-"))
    try:
        media = download_video(video.video_id, work, env, height=height)
        candidates = collect_candidates(media, work)
        chosen = choose_frames(candidates, env, max_frames=max_frames)
        return write_frames(transcript_path, video, chosen)
    finally:
        shutil.rmtree(work, ignore_errors=True)
