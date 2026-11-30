import json
from pathlib import Path

from pypdf import PdfReader

from transcriber.digest_pdf import assign_frames, load_manifests, parse_digest, render_digest_pdf
from transcriber.digest_pdf import FrameAsset

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "digest-2026-11-30.md"


def _text(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _links(path: Path) -> list[str]:
    found = []
    reader = PdfReader(str(path))
    for page in reader.pages:
        for annot in page.get("/Annots") or []:
            obj = annot.get_object()
            action = obj.get("/A")
            if action and action.get("/URI"):
                found.append(str(action.get("/URI")))
    return found


def test_parser_keeps_the_sample_wording_and_video_ids():
    doc = parse_digest(FIXTURE.read_text(encoding="utf-8"))
    assert doc.title == "Digest — 2026-11-30"
    assert doc.preamble[0].startswith("**Overview:** 2 new AI Engineer talks")
    assert len(doc.sections) == 2
    assert doc.sections[0].heading.startswith("AI coding human cost")
    assert any(bullet.startswith("*Why it matters:*") for bullet in doc.sections[0].bullets)
    assert "Capitalaxōn" in doc.sections[1].raw
    assert [video.video_id for video in doc.videos] == ["6zJIyE-Wy_8", "cjiIvQqN5eI"]
    assert doc.videos[0].channel == "AI Engineer"
    assert doc.video_heading == "Videos"


def test_frames_are_placed_on_the_matching_section(tmp_path):
    doc = parse_digest(FIXTURE.read_text(encoding="utf-8"))
    first = tmp_path / "a.frames"
    second = tmp_path / "b.frames"
    first.mkdir()
    second.mkdir()
    (first / "01.jpg").write_bytes(b"jpg")
    (second / "01.jpg").write_bytes(b"jpg")
    manifests = {
        "6zJIyE-Wy_8": [
            FrameAsset(
                "6zJIyE-Wy_8",
                doc.videos[0].title,
                doc.videos[0].url,
                12,
                "00:00:12",
                "Survey chart",
                0.9,
                first / "01.jpg",
            )
        ],
        "cjiIvQqN5eI": [
            FrameAsset(
                "cjiIvQqN5eI",
                doc.videos[1].title,
                doc.videos[1].url,
                40,
                "00:00:40",
                "Memory diagram",
                0.8,
                second / "01.jpg",
            )
        ],
    }
    placed = assign_frames(doc, manifests)
    assert placed[0][0].video_id == "6zJIyE-Wy_8"
    assert placed[1][0].video_id == "cjiIvQqN5eI"


def test_cli_pdf_writes_the_file_and_missing_digest_is_an_error(tmp_path):
    from transcriber.cli import main

    output = tmp_path / "out.pdf"
    assert main(["pdf", str(FIXTURE), "-o", str(output)]) == 0
    assert output.read_bytes().startswith(b"%PDF")
    assert main(["pdf", str(tmp_path / "missing.md")]) == 2


def test_pdf_keeps_wording_and_clickable_links(tmp_path):
    output = tmp_path / "2026-11-30.pdf"
    render_digest_pdf(FIXTURE.read_text(encoding="utf-8"), output)
    text = _text(output)
    assert "2 new AI Engineer talks" in text
    assert "52% prompt past intended stop time" in text
    assert "Why it matters:" in text
    assert "Capitalaxōn" in text
    assert "The True Cost of AI Coding" in text
    links = _links(output)
    assert "https://www.youtube.com/watch?v=6zJIyE-Wy_8" in links
    assert "https://www.youtube.com/watch?v=cjiIvQqN5eI" in links
    assert output.read_bytes().startswith(b"%PDF")


def test_pdf_embeds_a_frame_caption(tmp_path):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        jpeg = tmp_path / "chart.jpg"
        # 1x1 jpeg
        jpeg.write_bytes(
            bytes.fromhex(
                "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c1c2837292c30313434341f27393d38323c2e333432ffc0000b080001000101011100ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffda000c03010002110311003f00f7c0ffd9"
            )
        )
    else:
        jpeg = tmp_path / "chart.jpg"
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
                "color=c=white:s=320x180",
                "-frames:v",
                "1",
                str(jpeg),
            ],
            check=True,
        )
    folder = tmp_path / "transcripts" / "ai-engineer" / "2026-11-30-6zJIyE-Wy_8.frames"
    folder.mkdir(parents=True)
    (folder / "01-000012.jpg").write_bytes(jpeg.read_bytes())
    manifest = {
        "video_id": "6zJIyE-Wy_8",
        "title": "The True Cost of AI Coding — Scott Tolinski, @syntaxfm",
        "url": "https://www.youtube.com/watch?v=6zJIyE-Wy_8",
        "frames": [
            {
                "file": "01-000012.jpg",
                "timestamp": 12,
                "timestamp_label": "00:00:12",
                "caption": "Survey chart",
                "score": 0.9,
                "kind": "chart",
            }
        ],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_manifests([tmp_path / "transcripts"])
    output = tmp_path / "digest.pdf"
    render_digest_pdf(FIXTURE.read_text(encoding="utf-8"), output, loaded)
    text = _text(output)
    assert "00:00:12" in text
    assert "Survey chart" in text
    reader = PdfReader(str(output))
    resources = reader.pages[0]["/Resources"].get_object()
    assert "/XObject" in resources
    links = _links(output)
    assert any("t=12s" in link for link in links)
