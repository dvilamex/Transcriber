"""Render a digest markdown file to a compact PDF.

The wording is the markdown's. Emphasis and links are formatting, not new
sentences. Frames from ``*.frames/manifest.json`` sit under the section they
belong to, captioned with the video title and timestamp.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from fpdf import FPDF

FONT_DIR = Path(__file__).resolve().parent / "fonts"
_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_VIDEO_ID = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_-]{11})")
_COMMENT_ID = re.compile(r"video:([A-Za-z0-9_-]{11})")
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "and", "to", "for", "in", "on", "with", "from",
    "that", "this", "its", "into",
}


class PdfError(RuntimeError):
    pass


@dataclass
class Inline:
    kind: str
    text: str
    url: str = ""


@dataclass
class VideoRef:
    title: str
    url: str
    video_id: str
    channel: str
    raw: str


@dataclass
class Section:
    heading: str
    bullets: list[str] = field(default_factory=list)
    raw: str = ""


@dataclass
class DigestDoc:
    title: str
    preamble: list[str]
    sections: list[Section]
    videos: list[VideoRef]
    video_heading: str = "Videos"


@dataclass
class FrameAsset:
    video_id: str
    title: str
    url: str
    timestamp: float
    timestamp_label: str
    caption: str
    score: float
    path: Path


def iter_inlines(text: str) -> list[Inline]:
    """Split one line into text, bold, italic, and links. Words stay as written."""
    pattern = re.compile(
        r"\*\*\[([^\]]+)\]\(([^)]+)\)\*\*"
        r"|\[([^\]]+)\]\(([^)]+)\)"
        r"|\*\*([^*]+)\*\*"
        r"|\*([^*]+)\*"
    )
    pieces: list[Inline] = []
    cursor = 0
    for match in pattern.finditer(text):
        if match.start() > cursor:
            pieces.append(Inline("text", text[cursor : match.start()]))
        if match.group(1) is not None:
            pieces.append(Inline("link", match.group(1), match.group(2)))
        elif match.group(3) is not None:
            pieces.append(Inline("link", match.group(3), match.group(4)))
        elif match.group(5) is not None:
            pieces.append(Inline("bold", match.group(5)))
        else:
            pieces.append(Inline("italic", match.group(6)))
        cursor = match.end()
    if cursor < len(text):
        pieces.append(Inline("text", text[cursor:]))
    return pieces or [Inline("text", text)]


def _video_id_from_url(url: str) -> str:
    match = _VIDEO_ID.search(url)
    if match:
        return match.group(1)
    tail = url.rstrip("/").split("/")[-1]
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", tail):
        return tail
    return ""


def parse_video_line(line: str, pending_id: str = "") -> VideoRef:
    match = _LINK.search(line)
    title = match.group(1) if match else line
    url = match.group(2) if match else ""
    video_id = _video_id_from_url(url) or pending_id
    rest = line
    if match:
        rest = line[: match.start()] + line[match.end() :]
    rest = rest.replace("**", "").strip(" -—·\t")
    parts = [part.strip() for part in re.split(r"\s*(?:·|—)\s*", rest) if part.strip()]
    channel = parts[0] if parts else ""
    return VideoRef(title=title, url=url, video_id=video_id, channel=channel, raw=line)


def parse_digest(markdown: str) -> DigestDoc:
    title = ""
    preamble: list[str] = []
    sections: list[Section] = []
    videos: list[VideoRef] = []
    video_heading = "Videos"
    mode = "preamble"
    current: Section | None = None
    pending_id = ""
    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        if line.startswith("# "):
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            heading = line[3:].strip()
            if heading.casefold() in {"videos", "episodes"}:
                mode = "videos"
                video_heading = heading
                current = None
            else:
                mode = "section"
                current = Section(heading)
                sections.append(current)
            pending_id = ""
            continue
        comment = _COMMENT_ID.search(line)
        if comment and line.strip().startswith("<!--"):
            pending_id = comment.group(1)
            continue
        stripped = line.strip()
        if not stripped:
            continue
        if mode == "preamble":
            preamble.append(stripped)
        elif mode == "section" and current is not None:
            bullet = stripped[2:].strip() if stripped.startswith("- ") else stripped
            current.bullets.append(bullet)
            current.raw = (current.raw + "\n" + bullet).strip()
        elif mode == "videos" and stripped.startswith("- "):
            videos.append(parse_video_line(stripped[2:].strip(), pending_id))
            pending_id = ""
    return DigestDoc(
        title=title,
        preamble=preamble,
        sections=sections,
        videos=videos,
        video_heading=video_heading,
    )


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN.findall(text.casefold()) if token not in _STOP and len(token) > 2}


def assign_frames(
    doc: DigestDoc,
    manifests: dict[str, list[FrameAsset]],
    *,
    per_section: int = 3,
) -> dict[int, list[FrameAsset]]:
    """Map section index to the frames that illustrate it."""
    placement: dict[int, list[FrameAsset]] = {}
    used: set[tuple[str, str]] = set()
    for index, section in enumerate(doc.sections):
        text = f"{section.heading}\n{section.raw}"
        folded = text.casefold()
        heading_tokens = _tokens(section.heading)
        scored: list[tuple[int, VideoRef]] = []
        for video in doc.videos:
            score = 0
            if video.video_id and video.video_id in text:
                score += 5
            overlap = len(_tokens(video.title) & heading_tokens)
            score += overlap * 2
            channel = video.channel.casefold().strip()
            if channel and channel in folded:
                score += 1
            if score:
                scored.append((score, video))
        if not scored:
            continue
        scored.sort(key=lambda item: -item[0])
        best = scored[0][0]
        # A channel credit alone ties every video on that show. Require the
        # best score to include a title or id hit when more than one video matches.
        contenders = [video for score, video in scored if score == best]
        if len(contenders) > 1 and best <= 1:
            titled = [(score, video) for score, video in scored if score > 1]
            contenders = [video for score, video in titled[:1]]
        picked: list[FrameAsset] = []
        for video in contenders:
            pool = sorted(manifests.get(video.video_id, []), key=lambda frame: -frame.score)
            for frame in pool:
                key = (frame.video_id, frame.timestamp_label)
                if key in used:
                    continue
                picked.append(frame)
                used.add(key)
                if len(picked) >= per_section:
                    break
            if len(picked) >= per_section:
                break
        if picked:
            placement[index] = picked
    return placement


def load_manifests(roots: list[Path]) -> dict[str, list[FrameAsset]]:
    found: dict[str, list[FrameAsset]] = {}
    for root in roots:
        if not root or not root.exists():
            continue
        for manifest_path in root.glob("**/*.frames/manifest.json"):
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            video_id = str(data.get("video_id") or "")
            title = str(data.get("title") or "")
            url = str(data.get("url") or "")
            frames: list[FrameAsset] = []
            for item in data.get("frames") or []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("file") or "")
                path = manifest_path.parent / name
                if not name or not path.is_file():
                    continue
                try:
                    score = float(item.get("score") or 0)
                except (TypeError, ValueError):
                    score = 0.0
                frames.append(
                    FrameAsset(
                        video_id=video_id,
                        title=title,
                        url=url,
                        timestamp=float(item.get("timestamp") or 0),
                        timestamp_label=str(item.get("timestamp_label") or ""),
                        caption=str(item.get("caption") or ""),
                        score=score,
                        path=path,
                    )
                )
            if video_id and frames:
                found[video_id] = frames
    return found


class _DigestPDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Sans", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, str(self.page_no()), align="C")


def _add_fonts(pdf: FPDF) -> None:
    regular = FONT_DIR / "LiberationSans-Regular.ttf"
    if not regular.is_file():
        raise PdfError(f"Bundled font missing: {regular}")
    pdf.add_font("Sans", "", str(FONT_DIR / "LiberationSans-Regular.ttf"))
    pdf.add_font("Sans", "B", str(FONT_DIR / "LiberationSans-Bold.ttf"))
    pdf.add_font("Sans", "I", str(FONT_DIR / "LiberationSans-Italic.ttf"))
    pdf.add_font("Sans", "BI", str(FONT_DIR / "LiberationSans-BoldItalic.ttf"))


def _write_inlines(pdf: _DigestPDF, text: str, height: float, size: float) -> None:
    pdf.set_text_color(20, 20, 20)
    for piece in iter_inlines(text):
        if piece.kind == "bold":
            pdf.set_font("Sans", "B", size)
            pdf.set_text_color(20, 20, 20)
            pdf.write(height, piece.text)
        elif piece.kind == "italic":
            pdf.set_font("Sans", "I", size)
            pdf.set_text_color(20, 20, 20)
            pdf.write(height, piece.text)
        elif piece.kind == "link":
            pdf.set_font("Sans", "B", size)
            pdf.set_text_color(16, 74, 130)
            pdf.write(height, piece.text, link=piece.url)
            pdf.set_text_color(20, 20, 20)
        else:
            pdf.set_font("Sans", "", size)
            pdf.set_text_color(20, 20, 20)
            pdf.write(height, piece.text)
    pdf.set_font("Sans", "", size)
    pdf.set_text_color(20, 20, 20)


def _frame_caption(frame: FrameAsset) -> str:
    label = frame.timestamp_label or _clock(frame.timestamp)
    title = frame.title or frame.video_id
    caption = f"{title} · {label}"
    extra = " ".join(frame.caption.split())
    if extra:
        caption = f"{caption} — {extra}"
    if len(caption) > 180:
        caption = caption[:177].rstrip() + "..."
    return caption


def _clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _watch_url(frame: FrameAsset) -> str:
    if not frame.url:
        return ""
    seconds = max(0, int(frame.timestamp))
    join = "&" if "?" in frame.url else "?"
    return f"{frame.url}{join}t={seconds}s"


def _draw_frames(pdf: _DigestPDF, frames: list[FrameAsset]) -> None:
    if not frames:
        return
    usable = pdf.w - pdf.l_margin - pdf.r_margin
    rows = [frames[index : index + 2] for index in range(0, len(frames), 2)]
    for row in rows:
        gap = 3.0
        col_w = usable if len(row) == 1 else (usable - gap) / 2
        max_h = 52.0 if len(row) == 1 else 44.0
        if pdf.will_page_break(max_h + 12):
            pdf.add_page()
        y = pdf.get_y()
        bottoms = [y]
        for index, frame in enumerate(row):
            x = pdf.l_margin + index * (col_w + gap)
            try:
                info = pdf.image(
                    frame.path,
                    x=x,
                    y=y,
                    w=col_w,
                    h=max_h,
                    keep_aspect_ratio=True,
                    link=_watch_url(frame) or "",
                    alt_text=_frame_caption(frame),
                )
                drawn_h = float(info.rendered_height)
            except Exception:
                continue
            pdf.set_xy(x, y + drawn_h + 0.8)
            pdf.set_font("Sans", "I", 7.5)
            pdf.set_text_color(80, 80, 80)
            pdf.multi_cell(col_w, 3.2, _frame_caption(frame))
            bottoms.append(pdf.get_y())
        pdf.set_xy(pdf.l_margin, max(bottoms) + 1.5)
        pdf.set_text_color(20, 20, 20)


def render_digest_pdf(
    markdown: str,
    output: Path,
    manifests: dict[str, list[FrameAsset]] | None = None,
) -> Path:
    doc = parse_digest(markdown)
    placement = assign_frames(doc, manifests or {})
    pdf = _DigestPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(14, 14, 14)
    _add_fonts(pdf)
    pdf.add_page()
    pdf.set_font("Sans", "B", 16)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(0, 7.5, doc.title or "Digest")
    pdf.ln(1)
    for paragraph in doc.preamble:
        _write_inlines(pdf, paragraph, 4.6, 10)
        pdf.ln(5.2)
    for index, section in enumerate(doc.sections):
        pdf.ln(1.5)
        pdf.set_font("Sans", "B", 12.5)
        pdf.set_text_color(20, 20, 20)
        pdf.multi_cell(0, 6, section.heading)
        pdf.ln(0.6)
        for bullet in section.bullets:
            pdf.set_font("Sans", "", 9.5)
            pdf.write(4.4, "• ")
            _write_inlines(pdf, bullet, 4.4, 9.5)
            pdf.ln(4.8)
        _draw_frames(pdf, placement.get(index, []))
    if doc.videos:
        pdf.ln(2)
        pdf.set_font("Sans", "B", 12.5)
        pdf.set_text_color(20, 20, 20)
        pdf.multi_cell(0, 6, doc.video_heading)
        pdf.ln(0.6)
        for video in doc.videos:
            pdf.set_font("Sans", "", 9.5)
            pdf.write(4.4, "• ")
            if video.url:
                pdf.set_text_color(16, 74, 130)
                pdf.set_font("Sans", "B", 9.5)
                pdf.write(4.4, video.title, link=video.url)
                pdf.set_text_color(20, 20, 20)
                pdf.set_font("Sans", "", 9.5)
                tail = video.raw
                match = _LINK.search(video.raw)
                if match:
                    tail = video.raw[match.end() :]
                tail = tail.replace("**", "")
                if tail:
                    pdf.write(4.4, tail)
            else:
                _write_inlines(pdf, video.raw, 4.4, 9.5)
            pdf.ln(4.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output))
    return output


def render_pdf_file(digest: str, output: str | None = None, frames_dir: str | None = None) -> int:
    source = Path(digest)
    if not source.is_file():
        raise PdfError(f"Digest not found: {source}")
    target = Path(output) if output else source.with_suffix(".pdf")
    roots = []
    if frames_dir:
        roots.append(Path(frames_dir))
    roots.append(source.resolve().parent.parent / "transcripts")
    roots.append(Path("transcripts"))
    markdown = source.read_text(encoding="utf-8")
    render_digest_pdf(markdown, target, load_manifests(roots))
    print(target)
    return 0
