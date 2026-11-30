import json

from transcriber.config import RuntimeEnv, load_runtime_env
from transcriber.transcript import (
    TranscriptFailure,
    _fetch_youtubegpt,
    fetch_transcript,
    player_client_names,
)


ENGLISH = (
    "The founder said that the market is not ready and that inference costs "
    "are falling. We have seen this in the last year and it will matter."
)


def test_player_clients_and_hosted_fallbacks_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("YOUTUBE_PLAYER_CLIENTS", "android, tv_embedded")
    monkeypatch.setenv("TRANSCRIPT_HOSTED_FALLBACKS", "off")
    monkeypatch.setenv("YOUTUBEGPT_TRANSCRIPT_URL", "https://example.test/gpt")
    env = load_runtime_env()
    assert player_client_names(env) == ["android", "tv_embedded"]
    assert env.hosted_fallbacks == ()
    assert env.youtubegpt_url == "https://example.test/gpt"
    defaults = player_client_names(RuntimeEnv())
    assert defaults[0] is None
    assert "android" in defaults
    assert "mediaconnect" in defaults


def test_ytdlp_retries_the_next_player_client(monkeypatch):
    calls = []

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            clients = (self.opts.get("extractor_args") or {}).get("youtube", {}).get("player_client")
            client = clients[0] if clients else "default"
            calls.append(client)
            if client != "android":
                raise RuntimeError("Sign in to confirm you're not a bot")
            return {
                "duration": 12,
                "subtitles": {
                    "en": [{"ext": "vtt", "url": "https://example.test/c.vtt", "name": "English"}]
                },
            }

    vtt = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\n"
        + ENGLISH
        + "\n"
    )
    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr("transcriber.transcript.get_bytes", lambda *args, **kwargs: vtt.encode())
    env = RuntimeEnv(hosted_fallbacks=(), youtube_player_clients=("default", "android"))
    # fetch_transcript tries the caption API first; point that at a hard failure.
    monkeypatch.setattr(
        "transcriber.transcript._fetch_api",
        lambda video_id, env: (_ for _ in ()).throw(TranscriptFailure("blocked")),
    )
    result = fetch_transcript("abcdefghijk", env)
    assert result.source == "yt-dlp:android"
    assert calls == ["default", "android"]
    assert "inference costs" in result.segments[0].text


def test_youtubegpt_parser_uses_the_configured_url(monkeypatch):
    seen = {}

    def fake_get(url, timeout=30, proxy=None, headers=None):
        seen["url"] = url
        payload = {
            "ok": True,
            "segments": [{"start": 1500, "duration": 2000, "text": ENGLISH}],
            "track": {"language": "en"},
            "video": {"durationSeconds": 90},
        }
        return json.dumps(payload).encode()

    monkeypatch.setattr("transcriber.transcript.get_bytes", fake_get)
    env = RuntimeEnv(youtubegpt_url="https://example.test/transcript")
    result = _fetch_youtubegpt("abcdefghijk", env)
    assert seen["url"].startswith("https://example.test/transcript?")
    assert "v=abcdefghijk" in seen["url"]
    assert result.source == "youtubegpt"
    assert result.segments[0].start == 1.5
    assert result.duration_seconds == 90


def test_fetch_order_skips_hosted_apis_when_disabled(monkeypatch):
    order = []

    def boom(name):
        def inner(video_id, env):
            order.append(name)
            raise TranscriptFailure("nope")

        return inner

    monkeypatch.setattr("transcriber.transcript._fetch_api", boom("api"))
    monkeypatch.setattr("transcriber.transcript._fetch_ytdlp", boom("ytdlp"))
    monkeypatch.setattr("transcriber.transcript._fetch_youtubegpt", boom("gpt"))
    monkeypatch.setattr("transcriber.transcript._fetch_ytconverter", boom("conv"))
    monkeypatch.setattr("transcriber.transcript._fetch_supadata", boom("supa"))
    env = RuntimeEnv(hosted_fallbacks=(), supadata_api_key="")
    try:
        fetch_transcript("abcdefghijk", env)
    except Exception as exc:
        message = str(exc)
        assert "youtube-transcript-api" in message
        assert "yt-dlp" in message
        assert "youtubegpt" not in message
    else:
        raise AssertionError("expected transcript error")
    assert order == ["api", "ytdlp"]
