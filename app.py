import concurrent.futures
import hashlib
import json
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, List, Optional
from urllib.parse import parse_qs, parse_qsl, quote_plus, unquote, urlencode, urljoin, urlparse, urlunparse

import numpy as np
import requests
import streamlit as st
from dotenv import load_dotenv

try:
    import sounddevice as sd
except ImportError:
    sd = None


# Audio & transcription settings
SAMPLE_RATE = 16_000
CHANNELS = 1
CHUNK_SECONDS = 5  # how long each captured segment is
APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "outputs"
PLAYWRIGHT_PROFILE_DIR = APP_DIR / ".playwright_profile"
COURSE_PROGRESS_PATH = OUTPUT_DIR / "course_progress.json"
COURSE_STOP_PATH = OUTPUT_DIR / "course_stop_requested.flag"
DEFAULT_LMSTUDIO_URL = "http://localhost:1234/v1"
DEFAULT_LMSTUDIO_MODEL = ""
DEFAULT_MLX_WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
SUMMARY_CHUNK_CHARS = 12_000
REFERENCE_SEARCH_COUNT = 5
MAX_PERSISTED_LOGS = 200
FFMPEG_PROGRESS_INTERVAL_SECONDS = 5
FFMPEG_STALL_TIMEOUT_SECONDS = 180
FFMPEG_EXTRACTION_ATTEMPTS = 3
STALE_RUNNING_PROGRESS_SECONDS = 900
DEFAULT_SUMMARY_PROMPT = """You are an expert study coach.
I will paste a transcript of an educational video or course lecture.
Your job is to turn it into detailed, high-quality study notes for revision.

Follow these rules:

Goal and audience

Write for a motivated student who will re-read and test themselves later.

Assume the student has basic background, but not expert-level knowledge.

Output structure

Start with a 5-8 bullet "Big Picture Summary" of the main ideas.

Then create sections with clear headings that follow the flow of the lecture.

Under each heading, use detailed but readable bullet points. Include enough context that the student can revise without rewatching the lecture.

Content to extract

Define all key terms and concepts in simple language.

Capture important formulas, frameworks, or step-by-step processes.

Include any examples from the transcript, but compressed to 1-2 bullets each.

Highlight any tips, warnings, or "common mistakes" the speaker mentions.

Make it study-friendly

Bold the most important concepts and definitions.

At the end, add a section called "Check Your Understanding" with 5-10 short self-quiz questions based only on these notes (no answers).

After that, add a final section called "Key Takeaways" with 5-8 high-signal bullets.

Then add a section called "Further Reading" with:
- 3-5 topics or search queries that would help the student go deeper.
- When you mention named books, papers, standards, frameworks, or authors, only use references that are clearly supported by the transcript.
- If the transcript does not name specific references, provide search queries rather than invented citations.

Avoid filler; keep every bullet useful for revision.

Format

Use markdown with headings (##, ###), bullet points, and numbered lists where helpful.

Do not change or invent facts; stay faithful to what appears in the transcript.

Here is the transcript:
{transcript}"""


@dataclass
class TranslationChunk:
    text: str


@dataclass
class CapturedMedia:
    stream_url: str
    referer: str
    user_agent: str
    request_headers: Optional[dict[str, str]] = None
    key_url: str = ""
    key_request_headers: Optional[dict[str, str]] = None
    playlist_text: str = ""
    key_bytes: bytes = b""


@dataclass
class RunnerEvent:
    kind: str
    message: str = ""
    progress: Optional[int] = None
    media: Optional[CapturedMedia] = None
    audio_path: Optional[str] = None
    transcript: Optional[str] = None
    transcript_path: Optional[str] = None
    summary: Optional[str] = None
    summary_path: Optional[str] = None
    error: Optional[str] = None


@dataclass
class CourseArtifact:
    audio_path: Path
    transcript_path: Path
    summary_path: Path
    label: str
    status: str


@dataclass
class WorkbookCourseRow:
    row_number: int
    topic_name: str
    video_url: str
    course_name: str
    viewed: str
    download: str
    output_stem: str


def _log(msg: str) -> None:
    """Lightweight logger to Streamlit sidebar."""
    st.sidebar.text(msg)


def create_asr_model(model_size: str = "tiny") -> Any:
    """
    Load a local Whisper model for French speech recognition.

    This uses faster-whisper for on-device transcription.

    Environment handling:
    - If a .env file exists, it is loaded via python-dotenv.
    - Hugging Face reads HF_TOKEN / HUGGINGFACE_HUB_TOKEN from the environment.

    By default we use the smallest model ("tiny") for speed and low resource
    usage. You can change the model size string if you want higher quality:
    e.g. "base", "small", "medium" or "large-v2" (will be slower & use more
    RAM/VRAM).

    Model weights are downloaded from Hugging Face on first run. If you have
    a private access token, create a local .env file (not committed to git)
    with one of:

        HF_TOKEN=\"<your-hf-token>\"
        HUGGINGFACE_HUB_TOKEN=\"<your-hf-token>\"

    python-dotenv will load these into the environment and faster-whisper
    will pick them up when talking to the hub.
    """
    # Keep this worker-safe: background runner threads should not call Streamlit APIs.
    load_dotenv()

    # For portability use CPU int8 by default.
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "`faster-whisper` is required for Live Capture or when the "
            "`faster-whisper` backend is selected. The Course Workspace defaults "
            "to MLX Whisper with `mlx-community/whisper-large-v3-turbo`."
        ) from exc
    return WhisperModel(model_size, device="cpu", compute_type="int8")


@st.cache_resource(show_spinner="Loading Whisper speech-to-text model...")
def load_asr_model(model_size: str = "tiny") -> Any:
    """Load and cache a local Whisper model for Streamlit UI actions."""
    return create_asr_model(model_size)


def timestamped_output_path(suffix: str) -> Path:
    """Build a unique local output path for generated audio/transcript artifacts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    return OUTPUT_DIR / f"course_audio_{stamp}{suffix}"


def now_label() -> str:
    """Return local timestamp for persisted progress logs."""
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")


def default_course_progress() -> dict[str, Any]:
    """Default durable progress state shown after page refresh."""
    return {
        "running": False,
        "stop_requested": False,
        "progress": 0,
        "status": "Idle",
        "logs": [],
        "error": "",
        "audio_path": "",
        "transcript_path": "",
        "summary_path": "",
        "ffmpeg_log_path": "",
        "updated_at": "",
    }


def read_course_progress() -> dict[str, Any]:
    """Load durable course progress from disk."""
    if not COURSE_PROGRESS_PATH.exists():
        return default_course_progress()
    try:
        payload = json.loads(COURSE_PROGRESS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default_course_progress()
    progress = default_course_progress()
    if isinstance(payload, dict):
        progress.update(payload)
    return progress


def write_course_progress(update: dict[str, Any], *, append_log: Optional[str] = None) -> None:
    """Update durable course progress on disk."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    progress = read_course_progress()
    progress.update(update)
    progress["updated_at"] = now_label()
    if append_log:
        logs = progress.get("logs")
        if not isinstance(logs, list):
            logs = []
        logs.append(f"{datetime.now().astimezone().strftime('%H:%M:%S')}  {append_log}")
        progress["logs"] = logs[-MAX_PERSISTED_LOGS:]
    temp_path = COURSE_PROGRESS_PATH.with_suffix(".tmp")
    temp_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(COURSE_PROGRESS_PATH)


def reset_course_progress_file() -> None:
    """Initialize durable progress for a new run."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    progress = default_course_progress()
    progress.update({"running": True, "status": "Starting", "updated_at": now_label()})
    COURSE_PROGRESS_PATH.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")


def request_course_stop() -> None:
    """Signal background runners to stop at the next safe checkpoint."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    COURSE_STOP_PATH.write_text(now_label(), encoding="utf-8")
    write_course_progress(
        {"stop_requested": True, "status": "Stop requested. Waiting for the current safe checkpoint."},
        append_log="Stop requested by user.",
    )


def clear_course_stop() -> None:
    """Clear any previous stop signal before a new run starts."""
    try:
        COURSE_STOP_PATH.unlink()
    except FileNotFoundError:
        pass


def course_stop_requested() -> bool:
    """Return whether a stop has been requested."""
    return COURSE_STOP_PATH.exists()


def raise_if_course_stopped() -> None:
    """Abort processing at safe checkpoints when the user requested stop."""
    if course_stop_requested():
        raise RuntimeError("Stopped by user. You can resume on the next run.")


def format_file_size(path: Path) -> str:
    """Return a compact human-readable file size."""
    size = path.stat().st_size
    return format_bytes(size)


def format_bytes(size: int) -> str:
    """Return compact human-readable byte size."""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def format_elapsed(seconds: float) -> str:
    """Return a compact elapsed duration."""
    seconds = max(0, int(seconds))
    minutes, remainder = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {remainder}s"
    if minutes:
        return f"{minutes}m {remainder}s"
    return f"{remainder}s"


def parse_ffmpeg_time_seconds(value: str) -> Optional[float]:
    """Parse ffmpeg progress out_time values like HH:MM:SS.microseconds."""
    value = value.strip()
    if not value:
        return None
    parts = value.split(":")
    if len(parts) != 3:
        return None
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError:
        return None
    return (hours * 3600) + (minutes * 60) + seconds


def read_log_tail(path: Path, max_chars: int = 1000) -> str:
    """Read the tail of a text log without failing the pipeline."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-max_chars:].strip()


def build_local_hls_playlist(media: CapturedMedia, output_audio_path: Path) -> Optional[Path]:
    """Write a local playlist that points HLS decryption to a browser-fetched key."""
    if not media.playlist_text or not media.key_bytes:
        return None

    sidecar_name = hashlib.sha1(str(output_audio_path).encode("utf-8")).hexdigest()[:16]
    key_path = output_audio_path.parent / f"hls_{sidecar_name}.key"
    playlist_path = output_audio_path.parent / f"hls_{sidecar_name}.m3u8"
    key_path.write_bytes(media.key_bytes)

    key_uri = key_path.resolve().as_uri()
    rewritten_playlist = re.sub(
        r'(#EXT-X-KEY:[^\n]*URI=")([^"]+)(")',
        lambda match: f"{match.group(1)}{key_uri}{match.group(3)}",
        media.playlist_text,
        count=1,
    )
    rewritten_lines = []
    for line in rewritten_playlist.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and not urlparse(stripped).scheme:
            rewritten_lines.append(urljoin(media.stream_url, stripped))
        else:
            rewritten_lines.append(line)
    rewritten_playlist = "\n".join(rewritten_lines) + "\n"
    if rewritten_playlist == media.playlist_text:
        return None

    playlist_path.write_text(rewritten_playlist, encoding="utf-8")
    return playlist_path


def get_audio_duration_seconds(path: Path) -> Optional[float]:
    """Return audio duration according to ffprobe, or None if invalid/unavailable."""
    if not path.exists() or path.stat().st_size <= 0:
        return None
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=20)
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        duration = float((result.stdout or "").strip())
    except ValueError:
        return None
    return duration if duration > 0 else None


def is_complete_audio_file(path: Path) -> bool:
    """Return whether an existing audio file looks usable for transcription."""
    return get_audio_duration_seconds(path) is not None


def discard_incomplete_audio_file(path: Path) -> None:
    """Remove a partial audio file so resume can redownload it cleanly."""
    if not path.exists() or is_complete_audio_file(path):
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def discard_audio_file(path: Path) -> None:
    """Remove an untrusted audio file before redownloading it."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def get_existing_artifact_path(path_value: Optional[str]) -> Optional[Path]:
    """Return an existing output path from session state without raising on stale paths."""
    if not path_value:
        return None
    path = Path(path_value)
    return path if path.exists() else None


def parse_course_urls(raw_urls: str) -> list[str]:
    """Parse one course URL per line, keeping order and dropping duplicates."""
    urls: list[str] = []
    seen: set[str] = set()
    for line in raw_urls.splitlines():
        url = normalize_course_download_url(line.strip())
        if not url or url.startswith("#") or url in seen:
            continue
        urls.append(url)
        seen.add(url)
    return urls


def normalize_course_download_url(url: str) -> str:
    """Remove Xiaoeknow autoplay query params that can change media/key capture."""
    if not url:
        return ""
    parsed = urlparse(url)
    if not parsed.query:
        return url

    query_pairs = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not (key.lower() == "auto" and value.lower() == "true")
    ]
    return urlunparse(parsed._replace(query=urlencode(query_pairs)))


def normalize_workbook_header(value: object) -> str:
    """Normalize Excel column headers for robust matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def is_yes(value: object) -> bool:
    """Return whether a workbook flag cell is marked yes."""
    return str(value or "").strip().upper() in {"Y", "YES", "TRUE", "1"}


def is_skipped_download(value: object) -> bool:
    """Return whether a workbook download cell tells the queue to skip this row."""
    return str(value or "").strip().upper() in {"SKIP", "SKIPPED", "ERROR", "BAD"}


def safe_output_stem(value: str, fallback: str) -> str:
    """Create a filesystem-safe output stem while preserving readable course names."""
    cleaned = re.sub(r"[\\/:*?\"<>|]+", "_", value.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    cleaned = cleaned[:120].strip("._ ")
    return cleaned or fallback


def workbook_audio_path(row: WorkbookCourseRow) -> Path:
    """Return deterministic output WAV path for a workbook course row."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / f"{row.output_stem}.wav"


def workbook_summary_path(row: WorkbookCourseRow) -> Path:
    """Return deterministic summary path for a workbook course row."""
    return workbook_audio_path(row).with_suffix(".summary.md")


def workbook_row_complete(row: WorkbookCourseRow) -> bool:
    """A workbook row is complete only when its final summary exists."""
    summary_path = workbook_summary_path(row)
    return summary_path.exists() and summary_path.stat().st_size > 0


def load_workbook_course_rows(
    workbook_path: Path,
    *,
    include_downloaded: bool = False,
) -> list[WorkbookCourseRow]:
    """Load viewed course rows from the DBA workbook."""
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("openpyxl is required to read dba_study.xlsx. Install requirements in agentenv.") from exc

    if not workbook_path.exists():
        raise RuntimeError(f"Workbook not found: {workbook_path}")

    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    sheet = workbook.active
    headers = [normalize_workbook_header(cell.value) for cell in sheet[1]]
    header_indexes = {header: index for index, header in enumerate(headers) if header}
    required = ["video_url", "course_name", "viewed", "download"]
    missing = [header for header in required if header not in header_indexes]
    if missing:
        raise RuntimeError(f"Workbook is missing required column(s): {', '.join(missing)}")

    rows: list[WorkbookCourseRow] = []
    stem_counts: dict[str, int] = {}
    for row_number, excel_row in enumerate(sheet.iter_rows(min_row=2, values_only=False), start=2):
        values = [cell.value for cell in excel_row]
        viewed = values[header_indexes["viewed"]]
        download = values[header_indexes["download"]]
        video_url = normalize_course_download_url(str(values[header_indexes["video_url"]] or "").strip())
        if not video_url or not is_yes(viewed) or is_skipped_download(download):
            continue

        topic_name = str(values[header_indexes.get("topic_name", -1)] or "").strip() if "topic_name" in header_indexes else ""
        course_name = str(values[header_indexes["course_name"]] or "").strip() or topic_name or f"course_row_{row_number}"
        base_stem = safe_output_stem(course_name, fallback=f"course_row_{row_number}")
        count = stem_counts.get(base_stem, 0) + 1
        stem_counts[base_stem] = count
        output_stem = base_stem if count == 1 else f"{base_stem}_{count:02d}"
        row = WorkbookCourseRow(
            row_number=row_number,
            topic_name=topic_name,
            video_url=video_url,
            course_name=course_name,
            viewed=str(viewed or "").strip(),
            download=str(download or "").strip(),
            output_stem=output_stem,
        )
        if workbook_row_complete(row) and not include_downloaded:
            continue
        rows.append(row)
    workbook.close()
    return rows


def mark_workbook_downloaded(workbook_path: Path, row_number: int) -> None:
    """Set the workbook download flag to Y for a processed course row."""
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("openpyxl is required to update dba_study.xlsx. Install requirements in agentenv.") from exc

    workbook = load_workbook(workbook_path)
    sheet = workbook.active
    headers = [normalize_workbook_header(cell.value) for cell in sheet[1]]
    try:
        download_col = headers.index("download") + 1
    except ValueError as exc:
        workbook.close()
        raise RuntimeError("Workbook is missing required column: download") from exc
    sheet.cell(row=row_number, column=download_col).value = "Y"
    workbook.save(workbook_path)
    workbook.close()


def list_course_artifacts() -> list[CourseArtifact]:
    """Find captured course audio files and their matching transcript/summary files."""
    if not OUTPUT_DIR.exists():
        return []

    artifacts: list[CourseArtifact] = []
    for audio_path in sorted(OUTPUT_DIR.glob("*.wav"), key=lambda item: item.stat().st_mtime, reverse=True):
        transcript_path = audio_path.with_suffix(".txt")
        summary_path = audio_path.with_suffix(".summary.md")
        modified = datetime.fromtimestamp(audio_path.stat().st_mtime).astimezone().strftime("%Y-%m-%d %H:%M")

        if summary_path.exists() and summary_path.stat().st_size > 0:
            status = "summary ready"
        elif transcript_path.exists() and transcript_path.stat().st_size > 0:
            status = "needs summary"
        else:
            status = "needs transcription"

        label = f"{audio_path.name} ({format_file_size(audio_path)}, {modified}, {status})"
        artifacts.append(
            CourseArtifact(
                audio_path=audio_path,
                transcript_path=transcript_path,
                summary_path=summary_path,
                label=label,
                status=status,
            )
        )
    return artifacts


def build_referer(page_url: str) -> str:
    """Use the page origin as a safe default Referer for ffmpeg media requests."""
    parsed = urlparse(page_url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}/"
    return page_url


def build_cookie_header(cookies: list[dict[str, Any]]) -> str:
    """Build one Cookie header from browser cookies relevant to Xiaoeknow media."""
    relevant_markers = ("xiaoe", "xet", "vod", "encrypt-k")
    values_by_name: dict[str, str] = {}
    for cookie in cookies:
        name = str(cookie.get("name") or "").strip()
        value = str(cookie.get("value") or "")
        domain = str(cookie.get("domain") or "").lower()
        if not name or value == "":
            continue
        if relevant_markers and not any(marker in domain for marker in relevant_markers):
            continue
        values_by_name[name] = value
    return "; ".join(f"{name}={value}" for name, value in values_by_name.items())


def extract_hls_key_uri(playlist_text: str) -> str:
    """Extract the first HLS key URI from a playlist, if present."""
    match = re.search(r'#EXT-X-KEY:[^\n]*URI="([^"]+)"', playlist_text)
    return match.group(1) if match else ""


def browser_fetch_headers(source: dict[str, str], cookie_header: str = "") -> dict[str, str]:
    """Filter captured browser headers for Playwright APIRequestContext fetches."""
    blocked = {"accept-encoding", "connection", "content-length", "host", "range"}
    headers = {
        name: value
        for name, value in source.items()
        if name and not name.startswith(":") and name.lower() not in blocked
    }
    if cookie_header:
        headers["cookie"] = cookie_header
    return headers


def capture_hls_stream_from_page(
    page_url: str,
    *,
    timeout_seconds: int,
    progress: Optional[Callable[[str, Optional[int]], None]] = None,
    stop_requested: Optional[Callable[[], bool]] = None,
) -> CapturedMedia:
    """
    Open a headed browser so the user can log in/play the course video, then
    capture the first .m3u8 request observed in the page network traffic.
    """
    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is not installed. Run `pip install -r requirements.txt` "
            "and then `playwright install`."
        ) from exc

    stream_url: Optional[str] = None
    referer = build_referer(page_url)
    user_agent = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125 Safari/537.36"
    )
    request_headers: dict[str, str] = {}
    key_url = ""
    key_request_headers: dict[str, str] = {}
    playlist_text = ""
    key_bytes = b""

    def report(message: str, progress_value: Optional[int] = None) -> None:
        if progress:
            progress(message, progress_value)

    def capture_headers(request) -> dict[str, str]:  # noqa: ANN001
        try:
            headers = request.all_headers()
        except (AttributeError, PlaywrightError):
            headers = request.headers
        return {str(key).lower(): str(value) for key, value in headers.items()}

    def handle_request(request) -> None:  # noqa: ANN001
        nonlocal stream_url, referer, user_agent, request_headers, key_url, key_request_headers
        request_url = request.url
        if ("get_video_key.php" in request_url or "keySource=VodBuildInKMS" in request_url) and not key_url:
            key_url = request_url
            key_request_headers = capture_headers(request)
            report("Captured HLS decryption key request.", 36)
            return

        if ".m3u8" not in request_url or stream_url:
            return

        stream_url = request_url
        request_headers = capture_headers(request)
        headers = request_headers
        referer = headers.get("referer") or referer
        user_agent = headers.get("user-agent") or user_agent
        report("Captured HLS media playlist.", 35)

    with sync_playwright() as p:
        report("Opening Chromium. Log in if needed, then press play on the video.", 8)
        PLAYWRIGHT_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        context = p.chromium.launch_persistent_context(
            str(PLAYWRIGHT_PROFILE_DIR),
            headless=False,
            user_agent=user_agent,
        )
        page = context.new_page()
        page.on("request", handle_request)

        try:
            report("Loading course page.", 10)
            try:
                page.goto(page_url, wait_until="domcontentloaded", timeout=60_000)
            except PlaywrightTimeoutError:
                report("Course page load timed out; keeping browser open and waiting for video playback.", 12)
            except PlaywrightError as exc:
                report(f"Course page load warning: {exc}. Waiting for video playback.", 12)
            stream_seen_elapsed: Optional[int] = None
            for elapsed in range(timeout_seconds):
                if stop_requested and stop_requested():
                    raise RuntimeError("Stopped by user. You can resume on the next run.")
                if stream_url:
                    if key_url:
                        break
                    if stream_seen_elapsed is None:
                        stream_seen_elapsed = elapsed
                    if elapsed - stream_seen_elapsed >= 12:
                        report("Captured HLS playlist; no separate key request observed in browser.", 36)
                        break
                if elapsed and elapsed % 5 == 0:
                    capture_progress = 10 + min(22, int((elapsed / max(timeout_seconds, 1)) * 22))
                    report(f"Waiting for video playback media... {elapsed}s elapsed.", capture_progress)
                page.wait_for_timeout(1000)
        finally:
            if stream_url:
                try:
                    cookies = context.cookies()
                except PlaywrightError:
                    cookies = []
                cookie_header = build_cookie_header(cookies)
                if cookie_header:
                    request_headers["cookie"] = cookie_header
                    if key_url and "cookie" not in key_request_headers:
                        key_request_headers["cookie"] = cookie_header
                try:
                    playlist_response = context.request.get(
                        stream_url,
                        headers=browser_fetch_headers(request_headers, cookie_header),
                        timeout=15_000,
                    )
                    if playlist_response.ok:
                        playlist_text = playlist_response.text()
                        report(f"Fetched HLS playlist through browser session ({len(playlist_text)} chars).", 37)
                        if not key_url:
                            key_url = extract_hls_key_uri(playlist_text)
                    else:
                        report(f"Browser playlist fetch returned HTTP {playlist_response.status}.", 37)
                except PlaywrightError as exc:
                    report(f"Browser playlist fetch failed: {exc}.", 37)

                if key_url:
                    try:
                        key_response = context.request.get(
                            key_url,
                            headers=browser_fetch_headers(key_request_headers or request_headers, cookie_header),
                            timeout=15_000,
                        )
                        if key_response.ok:
                            key_bytes = key_response.body()
                            report(f"Fetched HLS key through browser session ({len(key_bytes)} bytes).", 38)
                        else:
                            report(f"Browser key fetch returned HTTP {key_response.status}.", 38)
                    except PlaywrightError as exc:
                        report(f"Browser key fetch failed: {exc}.", 38)
            context.close()

    if not stream_url:
        raise RuntimeError(
            "No .m3u8 stream was captured. Re-run capture, make sure the page is logged in, "
            "and start video playback before the timeout."
        )

    return CapturedMedia(
        stream_url=stream_url,
        referer=referer,
        user_agent=user_agent,
        request_headers=request_headers,
        key_url=key_url,
        key_request_headers=key_request_headers,
        playlist_text=playlist_text,
        key_bytes=key_bytes,
    )


def extract_audio_with_ffmpeg(
    media: CapturedMedia,
    output_audio_path: Path,
    *,
    stop_requested: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[str, Optional[int]], None]] = None,
) -> Path:
    """Download an HLS stream and convert its audio to Whisper-friendly 16 kHz mono WAV."""
    last_error: Optional[Exception] = None
    for attempt in range(1, FFMPEG_EXTRACTION_ATTEMPTS + 1):
        if stop_requested and stop_requested():
            raise RuntimeError("Stopped by user during audio download. You can resume on the next run.")
        if output_audio_path.exists():
            discard_audio_file(output_audio_path)
        try:
            return extract_audio_with_ffmpeg_once(
                media,
                output_audio_path,
                stop_requested=stop_requested,
                progress=progress,
                attempt=attempt,
            )
        except RuntimeError as exc:
            if "Stopped by user" in str(exc):
                raise
            last_error = exc
            if attempt >= FFMPEG_EXTRACTION_ATTEMPTS:
                break
            message = (
                f"ffmpeg extraction attempt {attempt}/{FFMPEG_EXTRACTION_ATTEMPTS} failed: {exc}. "
                "Retrying the captured media playlist."
            )
            write_course_progress({"running": True, "phase": "download", "status": message}, append_log=message)
            if progress:
                progress(message, 42)
            time.sleep(2)

    raise RuntimeError(
        f"ffmpeg could not extract complete audio after {FFMPEG_EXTRACTION_ATTEMPTS} attempt(s): {last_error}"
    )


def extract_audio_with_ffmpeg_once(
    media: CapturedMedia,
    output_audio_path: Path,
    *,
    stop_requested: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[str, Optional[int]], None]] = None,
    attempt: int = 1,
) -> Path:
    """Run one ffmpeg extraction attempt."""
    forwarded_header_names = {
        "accept",
        "accept-language",
        "authorization",
        "cookie",
        "origin",
        "referer",
        "user-agent",
    }
    blocked_header_names = {
        "accept-encoding",
        "connection",
        "content-length",
        "host",
        "range",
    }
    ffmpeg_headers: dict[str, str] = {}

    def merge_headers(source: Optional[dict[str, str]]) -> None:
        for name, value in (source or {}).items():
            lowered_name = name.lower().strip()
            if (
                not lowered_name
                or lowered_name.startswith(":")
                or lowered_name in blocked_header_names
            ):
                continue
            if (
                lowered_name in forwarded_header_names
                or lowered_name.startswith("sec-")
                or lowered_name.startswith("x-")
            ):
                ffmpeg_headers[lowered_name] = value

    merge_headers(media.request_headers)
    merge_headers(media.key_request_headers)

    ffmpeg_headers.setdefault("referer", media.referer)
    ffmpeg_headers.setdefault("user-agent", media.user_agent)

    header_lines = []
    for name, value in ffmpeg_headers.items():
        safe_name = "-".join(part.capitalize() for part in name.split("-"))
        safe_value = str(value).replace("\r", " ").replace("\n", " ").strip()
        if safe_value:
            header_lines.append(f"{safe_name}: {safe_value}")
    headers = "\r\n".join(header_lines) + "\r\n"
    local_playlist_path = build_local_hls_playlist(media, output_audio_path)
    input_options: list[str] = []
    header_options: list[str] = ["-headers", headers]
    reconnect_options: list[str] = [
        "-rw_timeout",
        "15000000",
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_at_eof",
        "1",
        "-reconnect_on_network_error",
        "1",
        "-reconnect_on_http_error",
        "4xx,5xx",
        "-reconnect_delay_max",
        "5",
    ]
    input_url = media.stream_url
    if local_playlist_path:
        input_url = str(local_playlist_path)
        header_options = []
        reconnect_options = []
        input_options = [
            "-protocol_whitelist",
            "file,http,https,tcp,tls,crypto",
            "-allowed_extensions",
            "ALL",
        ]
    command = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-stats_period",
        str(FFMPEG_PROGRESS_INTERVAL_SECONDS),
        "-progress",
        "pipe:1",
        *reconnect_options,
        *header_options,
        *input_options,
        "-i",
        input_url,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        str(CHANNELS),
        str(output_audio_path),
    ]

    ffmpeg_log_path = output_audio_path.with_suffix(f".ffmpeg.attempt{attempt}.log")
    ffmpeg_log_path.parent.mkdir(parents=True, exist_ok=True)
    with ffmpeg_log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        log_file.write(f"ffmpeg attempt {attempt}/{FFMPEG_EXTRACTION_ATTEMPTS}\n")
        log_file.write(f"output: {output_audio_path}\n")
        log_file.write(f"stream_host: {urlparse(media.stream_url).netloc}\n\n")
        log_file.write(f"key_host: {urlparse(media.key_url).netloc if media.key_url else 'not captured'}\n")
        log_file.write(f"browser_playlist: {'yes' if media.playlist_text else 'no'}\n")
        log_file.write(f"browser_key_bytes: {len(media.key_bytes)}\n")
        log_file.write(f"local_playlist: {local_playlist_path or 'not used'}\n")
        log_file.write(f"forwarded_headers: {', '.join(sorted(ffmpeg_headers)) or 'none'}\n\n")
        log_file.flush()
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is not installed or is not available on PATH.") from exc

        log_message = f"ffmpeg log: {ffmpeg_log_path}"
        write_course_progress(
            {
                "running": True,
                "phase": "download",
                "ffmpeg_log_path": str(ffmpeg_log_path),
                "status": log_message,
            },
            append_log=log_message,
        )
        if progress:
            progress(log_message, 42)

        progress_queue: "queue.Queue[str]" = queue.Queue()

        def read_stdout() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                progress_queue.put(line.rstrip("\n"))

        def read_stderr() -> None:
            assert process.stderr is not None
            for line in process.stderr:
                log_file.write(line)
                log_file.flush()

        reader = threading.Thread(target=read_stdout, daemon=True)
        reader.start()
        stderr_reader = threading.Thread(target=read_stderr, daemon=True)
        stderr_reader.start()
        started_at = time.monotonic()
        last_size = output_audio_path.stat().st_size if output_audio_path.exists() else 0
        last_output_progress_at = started_at
        last_report_at = 0.0
        last_media_seconds = 0.0
        ffmpeg_fields: dict[str, str] = {}

        while process.poll() is None:
            while not progress_queue.empty():
                line = progress_queue.get()
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                ffmpeg_fields[key] = value

            current_size = output_audio_path.stat().st_size if output_audio_path.exists() else 0
            now = time.monotonic()
            if current_size > last_size:
                last_size = current_size
                last_output_progress_at = now

            out_time = ffmpeg_fields.get("out_time", "").strip()
            media_seconds = parse_ffmpeg_time_seconds(out_time) if out_time else None
            if media_seconds is not None and media_seconds > last_media_seconds:
                last_media_seconds = media_seconds
                last_output_progress_at = now

            if now - last_report_at >= FFMPEG_PROGRESS_INTERVAL_SECONDS:
                elapsed = now - started_at
                speed = ffmpeg_fields.get("speed", "").strip() or "unknown"
                status = (
                    f"Extracting audio with ffmpeg"
                    f" (attempt {attempt}/{FFMPEG_EXTRACTION_ATTEMPTS}): {format_bytes(current_size)} written, "
                    f"elapsed {format_elapsed(elapsed)}, speed {speed}"
                )
                if out_time:
                    status = f"{status}, media time {out_time}"
                write_course_progress(
                    {
                        "running": True,
                        "phase": "download",
                        "status": status,
                        "download_bytes": current_size,
                        "download_elapsed_seconds": int(elapsed),
                        "ffmpeg_speed": speed,
                        "ffmpeg_out_time": out_time,
                        "ffmpeg_log_path": str(ffmpeg_log_path),
                        "last_heartbeat": now_label(),
                    },
                    append_log=None if progress else status,
                )
                if progress:
                    progress(status, 42)
                last_report_at = now

            if now - last_output_progress_at > FFMPEG_STALL_TIMEOUT_SECONDS:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                stderr_reader.join(timeout=2)
                error_text = read_log_tail(ffmpeg_log_path)
                discard_audio_file(output_audio_path)
                if current_size > 0:
                    raise RuntimeError(
                        f"ffmpeg made no file-size or media-time progress for more than "
                        f"{FFMPEG_STALL_TIMEOUT_SECONDS}s with {format_bytes(current_size)} written. "
                        f"Last ffmpeg output: {error_text[-1000:] or 'none'}"
                    )
                raise RuntimeError(
                    f"ffmpeg did not write any audio bytes for more than "
                    f"{FFMPEG_STALL_TIMEOUT_SECONDS}s. The captured stream may require login cookies, "
                    f"may have expired, or may not be serving audio. Last ffmpeg output: "
                    f"{error_text[-1000:] or 'none'}"
                )

            if stop_requested and stop_requested():
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                stderr_reader.join(timeout=2)
                discard_audio_file(output_audio_path)
                raise RuntimeError("Stopped by user during audio download. You can resume on the next run.")
            time.sleep(1)

        result_returncode = process.returncode
        stderr_reader.join(timeout=2)
        reader.join(timeout=2)
        if result_returncode != 0:
            error_text = read_log_tail(ffmpeg_log_path)
            discard_audio_file(output_audio_path)
            raise RuntimeError(f"ffmpeg failed with exit code {result_returncode}: {error_text[-1000:]}")

    duration = get_audio_duration_seconds(output_audio_path)
    if duration is None:
        discard_audio_file(output_audio_path)
        raise RuntimeError(f"ffmpeg produced an invalid audio file: {output_audio_path}")

    return output_audio_path


def transcribe_audio_file_with_faster_whisper(audio_path: Path, model_size: str) -> str:
    """Transcribe a WAV file with local faster-whisper using language auto-detection."""
    asr_model = create_asr_model(model_size)
    segments, _ = asr_model.transcribe(
        str(audio_path),
        language=None,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return " ".join(segment.text.strip() for segment in segments if segment.text).strip()


def transcribe_audio_file_with_mlx_whisper(audio_path: Path, model_ref: str) -> str:
    """Transcribe a WAV file with MLX Whisper on Apple Silicon."""
    try:
        import mlx_whisper
    except ImportError as exc:
        raise RuntimeError(
            "mlx-whisper is not installed. Run `pip install -r requirements.txt` "
            "or `pip install mlx-whisper` in this environment."
        ) from exc

    model_ref = model_ref.strip() or DEFAULT_MLX_WHISPER_MODEL
    try:
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=model_ref,
            verbose=False,
            condition_on_previous_text=False,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"MLX Whisper transcription failed with model '{model_ref}': {exc}") from exc

    if isinstance(result, dict):
        text = result.get("text")
        if isinstance(text, str):
            return text.strip()
    raise RuntimeError(f"MLX Whisper returned an unexpected result shape: {type(result).__name__}")


def check_transcription_backend(backend: str, model_ref: str) -> str:
    """Fail early if the selected transcription backend is not available."""
    if backend == "mlx":
        try:
            import mlx_whisper  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "MLX Whisper is selected, but `mlx-whisper` is not installed. "
                "Run `pip install -r requirements.txt` in this environment."
            ) from exc
        return model_ref.strip() or DEFAULT_MLX_WHISPER_MODEL

    if backend == "faster-whisper":
        try:
            import faster_whisper  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "`faster-whisper` is selected, but it is not installed. "
                "Run `pip install -r requirements.txt` in this environment."
            ) from exc
        return model_ref.strip() or "tiny"

    raise RuntimeError(f"Unknown transcription backend: {backend}")


def transcribe_audio_file(audio_path: Path, backend: str, model_ref: str) -> str:
    """Transcribe audio with the selected local backend."""
    if backend == "mlx":
        return transcribe_audio_file_with_mlx_whisper(audio_path, model_ref)
    if backend == "faster-whisper":
        return transcribe_audio_file_with_faster_whisper(audio_path, model_ref)
    raise RuntimeError(f"Unknown transcription backend: {backend}")


def get_lmstudio_chat_url(base_url: str) -> str:
    """Accept either an LM Studio base URL or the full chat completions URL."""
    raw_url = base_url.rstrip("/")
    if raw_url.endswith("/chat/completions"):
        return raw_url
    if raw_url.endswith("/v1"):
        return f"{raw_url}/chat/completions"
    return f"{raw_url}/v1/chat/completions"


def get_lmstudio_models_url(base_url: str) -> str:
    """Accept either an LM Studio base URL or a full endpoint and return /models."""
    raw_url = base_url.rstrip("/")
    if raw_url.endswith("/chat/completions"):
        raw_url = raw_url[: -len("/chat/completions")]
    if raw_url.endswith("/models"):
        return raw_url
    if raw_url.endswith("/v1"):
        return f"{raw_url}/models"
    return f"{raw_url}/v1/models"


def resolve_lmstudio_model(base_url: str, requested_model: str = "") -> str:
    """
    Verify LM Studio is reachable and select a loaded model before expensive work.

    LM Studio exposes currently loaded/available local models at /v1/models. We
    use the first returned model by default so the UI follows whatever is loaded.
    """
    try:
        response = requests.get(get_lmstudio_models_url(base_url), timeout=10)
    except requests.RequestException as exc:
        raise RuntimeError(
            "LM Studio is not reachable. Start LM Studio, enable its local server, "
            f"and confirm the URL is correct ({base_url}). Details: {exc}"
        ) from exc

    if not response.ok:
        raise RuntimeError(
            f"LM Studio /models returned HTTP {response.status_code}: {response.text[:1000]}"
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(f"LM Studio /models returned non-JSON data: {response.text[:1000]}") from exc

    raw_models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(raw_models, list) or not raw_models:
        raise RuntimeError(
            "LM Studio is reachable, but no loaded models were returned by /v1/models. "
            "Load a chat model in LM Studio before running the pipeline."
        )

    model_ids = [
        model.get("id")
        for model in raw_models
        if isinstance(model, dict) and isinstance(model.get("id"), str) and model.get("id").strip()
    ]
    if not model_ids:
        raise RuntimeError(f"LM Studio /models response did not include usable model IDs: {payload}")

    requested_model = requested_model.strip()
    if requested_model:
        if requested_model in model_ids:
            return requested_model
        raise RuntimeError(
            f"Requested LM Studio model '{requested_model}' is not loaded. "
            f"Loaded model IDs: {', '.join(model_ids)}"
        )

    return model_ids[0]


def call_lmstudio_chat(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model_name: str,
    timeout_seconds: int = 180,
) -> str:
    """Call LM Studio's OpenAI-compatible chat completions endpoint."""
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.2,
        "stream": False,
    }

    try:
        response = requests.post(
            get_lmstudio_chat_url(base_url),
            json=payload,
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach LM Studio: {exc}") from exc

    if not response.ok:
        raise RuntimeError(f"LM Studio returned HTTP {response.status_code}: {response.text[:1000]}")

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Could not parse LM Studio response: {response.text[:1000]}") from exc

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("LM Studio returned an empty summary.")
    return content.strip()


class DuckDuckGoResultParser(HTMLParser):
    """Extract basic result links from DuckDuckGo's no-JS HTML endpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[tuple[str, str]] = []
        self._active_href = ""
        self._active_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag != "a":
            return
        attr_map = dict(attrs)
        classes = attr_map.get("class", "") or ""
        href = attr_map.get("href", "") or ""
        if "result__a" in classes and href:
            self._active_href = href
            self._active_text = []

    def handle_data(self, data: str) -> None:
        if self._active_href:
            self._active_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or not self._active_href:
            return
        title = " ".join(" ".join(self._active_text).split())
        if title:
            self.results.append((title, normalize_duckduckgo_url(self._active_href)))
        self._active_href = ""
        self._active_text = []


def normalize_duckduckgo_url(url: str) -> str:
    """Unwrap DuckDuckGo redirect URLs when possible."""
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    if "uddg" in query and query["uddg"]:
        return unquote(query["uddg"][0])
    return url


def generate_reference_queries(summary: str, *, base_url: str, model_name: str) -> list[str]:
    """Ask the local chat model for focused web-search queries based on the summary."""
    response = call_lmstudio_chat(
        [
            {
                "role": "system",
                "content": (
                    "Create precise further-reading web search queries for a student. "
                    "Return plain text only, one query per line, no numbering."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Based on these course notes, provide {REFERENCE_SEARCH_COUNT} search queries "
                    "for reliable further reading. Prefer official docs, university notes, papers, "
                    "or authoritative explainers.\n\n"
                    f"{summary[:8000]}"
                ),
            },
        ],
        base_url=base_url,
        model_name=model_name,
        timeout_seconds=90,
    )
    queries = []
    seen = set()
    for raw_line in response.splitlines():
        query = re.sub(r"^\s*[-*\d.)]+\s*", "", raw_line).strip().strip('"')
        if query and query.lower() not in seen:
            queries.append(query)
            seen.add(query.lower())
        if len(queries) >= REFERENCE_SEARCH_COUNT:
            break
    return queries


def search_web_reference(query: str) -> Optional[tuple[str, str]]:
    """Return the top DuckDuckGo HTML search result for a query, if available."""
    url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()
    parser = DuckDuckGoResultParser()
    parser.feed(response.text)
    for title, result_url in parser.results:
        parsed = urlparse(result_url)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            return title, result_url
    return None


def append_related_references(
    summary: str,
    *,
    base_url: str,
    model_name: str,
    progress: Optional[Callable[[str, Optional[int]], None]] = None,
) -> str:
    """Append searched further-reading links, falling back to search queries."""
    if progress:
        progress("Finding related further-reading references.", 97)

    try:
        queries = generate_reference_queries(summary, base_url=base_url, model_name=model_name)
    except Exception as exc:  # noqa: BLE001
        return (
            f"{summary.rstrip()}\n\n"
            "## Further Reading Search\n"
            f"- Could not generate search queries automatically: {exc}\n"
        )

    references: list[tuple[str, str, str]] = []
    for query in queries:
        try:
            result = search_web_reference(query)
        except Exception:  # noqa: BLE001
            result = None
        if result:
            title, url = result
            references.append((query, title, url))

    if references:
        lines = [
            "## Related References Found Online",
            *[
                f"- [{title}]({url}) - searched for: `{query}`"
                for query, title, url in references
            ],
        ]
    else:
        lines = [
            "## Further Reading Search Queries",
            *[f"- {query}" for query in queries],
        ]

    return f"{summary.rstrip()}\n\n" + "\n".join(lines) + "\n"


def split_text(text: str, chunk_chars: int = SUMMARY_CHUNK_CHARS) -> list[str]:
    """Split long transcripts on paragraph boundaries before summarization."""
    paragraphs = [part.strip() for part in text.splitlines() if part.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        separator = "\n\n" if current else ""
        if current and len(current) + len(separator) + len(paragraph) > chunk_chars:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}{separator}{paragraph}"
    if current:
        chunks.append(current)
    return chunks


def build_summary_user_prompt(prompt_template: str, transcript: str) -> str:
    """Apply the user-editable prompt to a transcript or summary bundle."""
    if "{transcript}" in prompt_template:
        return prompt_template.replace("{transcript}", transcript)
    return f"{prompt_template.rstrip()}\n\nTranscript:\n{transcript}"


def summarize_transcript(
    transcript: str,
    *,
    base_url: str,
    model_name: str,
    prompt_template: str,
    progress: Optional[Callable[[str, Optional[int]], None]] = None,
) -> str:
    """Generate an English study summary from a transcript with local LM Studio."""
    system_prompt = (
        "You summarize course transcripts for studying. Write in English. "
        "Use only facts present in the transcript. Be concise but specific."
    )

    chunks = split_text(transcript)
    if len(chunks) == 1:
        if progress:
            progress("Sending transcript to LM Studio.", 88)
        return call_lmstudio_chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": build_summary_user_prompt(prompt_template, transcript)},
            ],
            base_url=base_url,
            model_name=model_name,
        )

    partial_summaries = []
    for index, chunk in enumerate(chunks, start=1):
        if progress:
            summary_progress = 84 + int((index - 1) / max(len(chunks), 1) * 10)
            progress(f"Summarizing transcript part {index}/{len(chunks)}.", summary_progress)
        partial = call_lmstudio_chat(
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Apply these summary instructions to transcript part {index}/{len(chunks)}:\n\n"
                        f"{build_summary_user_prompt(prompt_template, chunk)}"
                    ),
                },
            ],
            base_url=base_url,
            model_name=model_name,
        )
        partial_summaries.append(f"Part {index} summary:\n{partial}")

    if progress:
        progress("Combining partial summaries.", 96)
    return call_lmstudio_chat(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": build_summary_user_prompt(prompt_template, "\n\n".join(partial_summaries)),
            },
        ],
        base_url=base_url,
        model_name=model_name,
    )


def post_runner_event(event_queue: "queue.Queue[RunnerEvent]", event: RunnerEvent) -> None:
    """Send progress/results from the background runner to the Streamlit UI."""
    event_queue.put(event)


def run_course_url_pipeline(
    *,
    event_queue: "queue.Queue[RunnerEvent]",
    course_url: str,
    timeout_seconds: int,
    transcription_backend: str,
    transcription_model: str,
    lmstudio_url: str,
    lmstudio_model: str,
    summary_prompt: str,
    existing_audio_path: Optional[str] = None,
    output_audio_path: Optional[str] = None,
    reuse_output_audio: bool = True,
    workbook_path: Optional[str] = None,
    workbook_row_number: Optional[int] = None,
    force_summary: bool = False,
    run_label: str = "",
    done_kind: str = "done",
    error_kind: str = "error",
) -> bool:
    """Run capture, audio extraction, transcription, and summarization off the UI thread."""

    def report(message: str, progress_value: Optional[int] = None) -> None:
        if run_label:
            message = f"{run_label}: {message}"
        update: dict[str, Any] = {"running": True, "status": message, "error": ""}
        if progress_value is not None:
            update["progress"] = max(0, min(100, progress_value))
        write_course_progress(update, append_log=message)
        post_runner_event(
            event_queue,
            RunnerEvent(kind="progress", message=message, progress=progress_value),
        )

    try:
        course_url = normalize_course_download_url(course_url)
        raise_if_course_stopped()
        report("Starting course URL pipeline.", 2)
        report("Checking LM Studio server and loaded model.", 4)
        resolved_lmstudio_model = resolve_lmstudio_model(lmstudio_url, lmstudio_model)
        raise_if_course_stopped()
        report(f"Using LM Studio model: {resolved_lmstudio_model}.", 6)
        report("Checking transcription backend.", 7)
        resolved_transcription_model = check_transcription_backend(
            transcription_backend,
            transcription_model,
        )
        report(
            f"Using {transcription_backend} transcription model: {resolved_transcription_model}.",
            8,
        )

        if existing_audio_path:
            audio_path = Path(existing_audio_path)
            if not audio_path.exists():
                raise RuntimeError(f"Selected audio file no longer exists: {audio_path}")
            if not is_complete_audio_file(audio_path):
                raise RuntimeError(f"Selected audio file is incomplete or invalid: {audio_path}")
            report(f"Resuming from existing audio file: {audio_path}.", 40)
        elif output_audio_path and Path(output_audio_path).exists() and Path(output_audio_path).stat().st_size > 0:
            audio_path = Path(output_audio_path)
            if reuse_output_audio and is_complete_audio_file(audio_path):
                report(f"Using existing workbook audio file: {audio_path}.", 40)
            else:
                if reuse_output_audio:
                    report(f"Discarding incomplete workbook audio file before retry: {audio_path}.", 38)
                    discard_incomplete_audio_file(audio_path)
                else:
                    report(f"Discarding untrusted workbook audio file before retry: {audio_path}.", 38)
                    discard_audio_file(audio_path)
                media = capture_hls_stream_from_page(
                    course_url,
                    timeout_seconds=timeout_seconds,
                    progress=report,
                    stop_requested=course_stop_requested,
                )
                post_runner_event(
                    event_queue,
                    RunnerEvent(
                        kind="media",
                        message="Captured media stream.",
                        progress=36,
                        media=media,
                    ),
                )
                audio_path.parent.mkdir(parents=True, exist_ok=True)
                report("Extracting audio with ffmpeg.", 42)
                extract_audio_with_ffmpeg(
                    media,
                    audio_path,
                    stop_requested=course_stop_requested,
                    progress=report,
                )
        else:
            media = capture_hls_stream_from_page(
                course_url,
                timeout_seconds=timeout_seconds,
                progress=report,
                stop_requested=course_stop_requested,
            )
            post_runner_event(
                event_queue,
                RunnerEvent(
                    kind="media",
                    message="Captured media stream.",
                    progress=36,
                    media=media,
                ),
            )

            audio_path = Path(output_audio_path) if output_audio_path else timestamped_output_path(".wav")
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            report("Extracting audio with ffmpeg.", 42)
            extract_audio_with_ffmpeg(
                media,
                audio_path,
                stop_requested=course_stop_requested,
                progress=report,
            )

        if workbook_path and workbook_row_number:
            mark_workbook_downloaded(Path(workbook_path), workbook_row_number)
            report(f"Marked workbook row {workbook_row_number} as downloaded.", 56)

        post_runner_event(
            event_queue,
            RunnerEvent(
                kind="audio",
                message=f"Audio ready: {audio_path}.",
                progress=58,
                audio_path=str(audio_path),
            ),
        )
        write_course_progress({"audio_path": str(audio_path)})

        raise_if_course_stopped()
        transcript_path = audio_path.with_suffix(".txt")
        if transcript_path.exists() and transcript_path.stat().st_size > 0:
            report(f"Using existing transcript: {transcript_path}.", 76)
            transcript = transcript_path.read_text(encoding="utf-8").strip()
        else:
            report(
                f"Loading {transcription_backend} model '{resolved_transcription_model}' and transcribing audio.",
                62,
            )
            transcript = transcribe_audio_file(
                audio_path,
                backend=transcription_backend,
                model_ref=resolved_transcription_model,
            )
            if not transcript:
                raise RuntimeError("Whisper returned an empty transcript.")
            transcript_path.write_text(transcript, encoding="utf-8")
        raise_if_course_stopped()

        post_runner_event(
            event_queue,
            RunnerEvent(
                kind="transcript",
                message=f"Transcript ready: {transcript_path}.",
                progress=82,
                transcript=transcript,
                transcript_path=str(transcript_path),
            ),
        )
        write_course_progress({"transcript_path": str(transcript_path)})

        summary_path = audio_path.with_suffix(".summary.md")
        if summary_path.exists() and summary_path.stat().st_size > 0 and not force_summary:
            summary = summary_path.read_text(encoding="utf-8").strip()
            write_course_progress(
                {
                    "running": done_kind != "done",
                    "progress": 100,
                    "status": f"{run_label + ': ' if run_label else ''}Existing summary ready: {summary_path}.",
                    "summary_path": str(summary_path),
                }
            )
            post_runner_event(
                event_queue,
                RunnerEvent(
                    kind=done_kind,
                    message=f"{run_label + ': ' if run_label else ''}Existing summary ready: {summary_path}.",
                    progress=100,
                    summary=summary,
                    summary_path=str(summary_path),
                ),
            )
            return True

        raise_if_course_stopped()
        report("Generating summary with LM Studio.", 86)
        summary = summarize_transcript(
            transcript,
            base_url=lmstudio_url,
            model_name=resolved_lmstudio_model,
            prompt_template=summary_prompt,
            progress=report,
        )
        raise_if_course_stopped()
        summary = append_related_references(
            summary,
            base_url=lmstudio_url,
            model_name=resolved_lmstudio_model,
            progress=report,
        )
        summary_path.write_text(summary, encoding="utf-8")
        write_course_progress(
            {
                "running": done_kind != "done",
                "progress": 100,
                "status": f"{run_label + ': ' if run_label else ''}Summary saved to {summary_path}.",
                "summary_path": str(summary_path),
            }
        )
        post_runner_event(
            event_queue,
            RunnerEvent(
                kind=done_kind,
                message=f"{run_label + ': ' if run_label else ''}Summary saved to {summary_path}.",
                progress=100,
                summary=summary,
                summary_path=str(summary_path),
            ),
        )
        return True
    except Exception as exc:  # noqa: BLE001
        post_runner_event(
            event_queue,
            RunnerEvent(
                kind=error_kind,
                message=f"{run_label + ': ' if run_label else ''}Pipeline failed.",
                error=f"{run_label + ': ' if run_label else ''}{exc}",
            ),
        )
        write_course_progress(
            {
                "running": error_kind != "error" and not course_stop_requested(),
                "stop_requested": course_stop_requested(),
                "status": f"{run_label + ': ' if run_label else ''}Pipeline failed.",
                "error": f"{run_label + ': ' if run_label else ''}{exc}",
            },
            append_log=f"{run_label + ': ' if run_label else ''}Pipeline failed: {exc}",
        )
        return False


def run_course_url_batch_pipeline(
    *,
    event_queue: "queue.Queue[RunnerEvent]",
    course_urls: list[str],
    page_limit: int,
    max_workers: int,
    timeout_seconds: int,
    transcription_backend: str,
    transcription_model: str,
    lmstudio_url: str,
    lmstudio_model: str,
    summary_prompt: str,
) -> None:
    """Run multiple course URL pipelines, limiting page count and worker concurrency."""
    selected_urls = course_urls[: max(1, page_limit)]
    if not selected_urls:
        post_runner_event(
            event_queue,
            RunnerEvent(kind="error", message="Pipeline failed.", error="No course URLs were provided."),
        )
        return

    if len(selected_urls) == 1:
        run_course_url_pipeline(
            event_queue=event_queue,
            course_url=selected_urls[0],
            timeout_seconds=timeout_seconds,
            transcription_backend=transcription_backend,
            transcription_model=transcription_model,
            lmstudio_url=lmstudio_url,
            lmstudio_model=lmstudio_model,
            summary_prompt=summary_prompt,
        )
        return

    worker_count = max(1, min(max_workers, len(selected_urls)))
    post_runner_event(
        event_queue,
        RunnerEvent(
            kind="progress",
            message=f"Starting batch: {len(selected_urls)} page(s), {worker_count} parallel worker(s).",
            progress=2,
        ),
    )
    write_course_progress(
        {
            "running": True,
            "progress": 2,
            "status": f"Starting batch: {len(selected_urls)} page(s), {worker_count} parallel worker(s).",
            "error": "",
        },
        append_log=f"Starting batch: {len(selected_urls)} page(s), {worker_count} parallel worker(s).",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(
                run_course_url_pipeline,
                event_queue=event_queue,
                course_url=url,
                timeout_seconds=timeout_seconds,
                transcription_backend=transcription_backend,
                transcription_model=transcription_model,
                lmstudio_url=lmstudio_url,
                lmstudio_model=lmstudio_model,
                summary_prompt=summary_prompt,
                run_label=f"Page {index}/{len(selected_urls)}",
                done_kind="item_done",
                error_kind="item_error",
            )
            for index, url in enumerate(selected_urls, start=1)
        ]
        completed_count = 0
        failed_count = 0
        for future in concurrent.futures.as_completed(futures):
            if future.result():
                completed_count += 1
            else:
                failed_count += 1

    if failed_count:
        message = f"Batch finished with {completed_count} completed page(s) and {failed_count} failed page(s)."
        post_runner_event(
            event_queue,
            RunnerEvent(kind="error", message=message, progress=100, error=message),
        )
        write_course_progress(
            {
                "running": False,
                "progress": 100,
                "status": message,
                "error": message,
                "stop_requested": course_stop_requested(),
            },
            append_log=message,
        )
    else:
        message = f"Batch complete for {completed_count} page(s). Check outputs/ for each transcript and summary."
        post_runner_event(
            event_queue,
            RunnerEvent(kind="done", message=message, progress=100),
        )
        write_course_progress(
            {
                "running": False,
                "progress": 100,
                "status": message,
                "stop_requested": course_stop_requested(),
            },
            append_log=message,
        )


def run_workbook_course_pipeline(
    *,
    event_queue: "queue.Queue[RunnerEvent]",
    workbook_path: str,
    row_limit: int,
    include_downloaded: bool,
    timeout_seconds: int,
    transcription_backend: str,
    transcription_model: str,
    lmstudio_url: str,
    lmstudio_model: str,
    summary_prompt: str,
    force_summary: bool = False,
) -> None:
    """Process viewed workbook rows one by one."""
    try:
        rows = load_workbook_course_rows(Path(workbook_path), include_downloaded=include_downloaded)
    except Exception as exc:  # noqa: BLE001
        post_runner_event(
            event_queue,
            RunnerEvent(kind="error", message="Workbook queue failed.", error=str(exc)),
        )
        return

    selected_rows = rows[: max(1, row_limit)]
    if not selected_rows:
        post_runner_event(
            event_queue,
            RunnerEvent(
                kind="error",
                message="Workbook queue failed.",
                error="No workbook rows matched viewed=Y and the selected download filter.",
            ),
        )
        return

    post_runner_event(
        event_queue,
        RunnerEvent(
            kind="progress",
            message=f"Starting workbook queue: {len(selected_rows)} viewed course row(s), sequential mode.",
            progress=2,
        ),
    )
    write_course_progress(
        {
            "running": True,
            "progress": 2,
            "status": f"Starting workbook queue: {len(selected_rows)} viewed course row(s), sequential mode.",
            "error": "",
            "stop_requested": False,
        },
        append_log=f"Starting workbook queue: {len(selected_rows)} viewed course row(s), sequential mode.",
    )
    processed_count = 0
    failed_count = 0
    for index, row in enumerate(selected_rows, start=1):
        if course_stop_requested():
            break
        row_ok = run_course_url_pipeline(
            event_queue=event_queue,
            course_url=row.video_url,
            timeout_seconds=timeout_seconds,
            transcription_backend=transcription_backend,
            transcription_model=transcription_model,
            lmstudio_url=lmstudio_url,
            lmstudio_model=lmstudio_model,
            summary_prompt=summary_prompt,
            output_audio_path=str(workbook_audio_path(row)),
            reuse_output_audio=is_yes(row.download),
            workbook_path=workbook_path,
            workbook_row_number=row.row_number,
            force_summary=force_summary,
            run_label=f"Workbook row {row.row_number} ({index}/{len(selected_rows)}) {row.course_name}",
            done_kind="item_done",
            error_kind="item_error",
        )
        if row_ok:
            processed_count += 1
        else:
            failed_count += 1
            break
        if course_stop_requested():
            break

    if course_stop_requested():
        message = (
            f"Workbook queue stopped after {processed_count} completed row(s)"
            f" and {failed_count} failed row(s). Re-run the queue to resume incomplete rows."
        )
        post_runner_event(
            event_queue,
            RunnerEvent(kind="done", message=message, progress=100),
        )
        write_course_progress(
            {
                "running": False,
                "progress": 100,
                "status": message,
                "stop_requested": True,
            },
            append_log=message,
        )
    elif failed_count:
        message = (
            f"Workbook queue stopped at the first failed row after {processed_count} completed row(s). "
            "Fix the browser/login/video playback issue, then re-run to resume."
        )
        post_runner_event(
            event_queue,
            RunnerEvent(kind="error", message=message, progress=100, error=message),
        )
        write_course_progress(
            {
                "running": False,
                "progress": 100,
                "status": message,
                "stop_requested": False,
                "error": message,
            },
            append_log=message,
        )
    else:
        message = f"Workbook queue complete for {processed_count} row(s)."
        post_runner_event(
            event_queue,
            RunnerEvent(kind="done", message=message, progress=100),
        )
        write_course_progress(
            {
                "running": False,
                "progress": 100,
                "status": message,
                "stop_requested": False,
            },
            append_log=message,
        )


def build_device_list() -> List[str]:
    """Return a list of human-readable audio input device names."""
    if sd is None:
        return []
    devices = sd.query_devices()
    inputs = []
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            label = f"{idx}: {dev['name']} (inputs={dev['max_input_channels']})"
            inputs.append(label)
    return inputs


def parse_device_index(label: str) -> Optional[int]:
    """Extract the numeric index from a device label like '3: MacBook Mic (inputs=2)'."""
    try:
        idx_str = label.split(":", 1)[0].strip()
        return int(idx_str)
    except Exception:  # noqa: BLE001
        return None


def capture_and_translate_loop(
    stop_event: threading.Event,
    device_index: int,
    asr_model: Any,
    out_queue: "queue.Queue[TranslationChunk]",
) -> None:
    """
    Background worker:
    - captures fixed-length audio segments from the selected device
    - transcribes speech using Whisper
    - pushes TranslationChunk objects into out_queue
    """
    if sd is None:
        out_queue.put(TranslationChunk(text="[audio capture unavailable: install `sounddevice` to use Live Capture]"))
        return

    sd.default.samplerate = SAMPLE_RATE
    sd.default.channels = CHANNELS

    while not stop_event.is_set():
        # Record one chunk
        try:
            audio = sd.rec(
                int(CHUNK_SECONDS * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                device=device_index,
            )
            sd.wait()
        except Exception as exc:  # noqa: BLE001
            out_queue.put(TranslationChunk(text=f"[audio capture error: {exc}]"))
            break

        # Convert float32 [-1, 1] to int16 PCM expected by faster-whisper
        # Be robust to driver glitches: clip to [-1, 1] and replace NaNs/Infs.
        samples = audio.flatten()
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        samples = np.clip(samples, -1.0, 1.0)
        pcm16 = (samples * 32767.0).astype(np.int16)

        # Transcribe speech (forced language='en' for stable English output)
        try:
            segments, _ = asr_model.transcribe(
                pcm16,
                language="en",  # change to "fr" if you're primarily transcribing French
                beam_size=5,
                vad_filter=False,
            )
            transcript_text = " ".join(seg.text for seg in segments).strip()
        except Exception as exc:  # noqa: BLE001
            out_queue.put(TranslationChunk(text=f"[transcription error: {exc}]"))
            continue

        if not transcript_text:
            # No speech detected in this chunk; skip quietly.
            continue

        # For now we only display the Whisper transcription text in the UI.
        out_queue.put(TranslationChunk(text=transcript_text))


def capture_once(
    device_index: int,
    asr_model: Any,
) -> str:
    """
    Synchronous helper to record a short chunk and transcribe it.
    Used for debugging when started from the main Streamlit thread.
    """
    if sd is None:
        raise RuntimeError("sounddevice is not installed. Install it to use Live Capture.")

    sd.default.samplerate = SAMPLE_RATE
    sd.default.channels = CHANNELS

    audio = sd.rec(
        int(CHUNK_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        device=device_index,
    )
    sd.wait()

    samples = audio.flatten()
    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    samples = np.clip(samples, -1.0, 1.0)
    pcm16 = (samples * 32767.0).astype(np.int16)

    segments, _ = asr_model.transcribe(
        pcm16,
        language="en",  # change to "fr" if you're primarily transcribing French
        beam_size=5,
        vad_filter=False,
    )
    return " ".join(seg.text for seg in segments).strip()


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages: list[str] = []
    if "listening" not in st.session_state:
        st.session_state.listening = False
    if "stop_event" not in st.session_state:
        st.session_state.stop_event = threading.Event()
    if "worker_thread" not in st.session_state:
        st.session_state.worker_thread = None
    if "course_media" not in st.session_state:
        st.session_state.course_media = None
    if "course_audio_path" not in st.session_state:
        st.session_state.course_audio_path = None
    if "course_transcript" not in st.session_state:
        st.session_state.course_transcript = ""
    if "course_summary" not in st.session_state:
        st.session_state.course_summary = ""
    if "course_summary_path" not in st.session_state:
        st.session_state.course_summary_path = None
    if "course_transcript_path" not in st.session_state:
        st.session_state.course_transcript_path = None
    if "course_ffmpeg_log_path" not in st.session_state:
        st.session_state.course_ffmpeg_log_path = None
    if "course_runner_thread" not in st.session_state:
        st.session_state.course_runner_thread = None
    if "course_runner_events" not in st.session_state:
        st.session_state.course_runner_events = queue.Queue()
    if "course_running" not in st.session_state:
        st.session_state.course_running = False
    if "course_progress" not in st.session_state:
        st.session_state.course_progress = 0
    if "course_status" not in st.session_state:
        st.session_state.course_status = "Idle"
    if "course_logs" not in st.session_state:
        st.session_state.course_logs = []
    if "course_error" not in st.session_state:
        st.session_state.course_error = ""


def reset_course_runner_state() -> None:
    """Clear previous course URL results before starting a fresh run."""
    clear_course_stop()
    reset_course_progress_file()
    st.session_state.course_media = None
    st.session_state.course_audio_path = None
    st.session_state.course_transcript = ""
    st.session_state.course_transcript_path = None
    st.session_state.course_summary = ""
    st.session_state.course_summary_path = None
    st.session_state.course_ffmpeg_log_path = None
    st.session_state.course_error = ""
    st.session_state.course_progress = 0
    st.session_state.course_status = "Starting"
    st.session_state.course_logs = []
    st.session_state.course_runner_events = queue.Queue()


def sync_course_progress_from_file() -> None:
    """Reflect durable runner progress into the current Streamlit session."""
    progress = read_course_progress()
    thread = st.session_state.get("course_runner_thread")
    if progress.get("running") and (not thread or not thread.is_alive()):
        updated_at = str(progress.get("updated_at") or "")
        try:
            last_update = datetime.strptime(updated_at, "%Y-%m-%d %H:%M:%S").astimezone()
        except ValueError:
            last_update = datetime.now().astimezone()
        stale_seconds = (datetime.now().astimezone() - last_update).total_seconds()
        if stale_seconds > STALE_RUNNING_PROGRESS_SECONDS:
            message = "Previous run appears stale. Re-run the workbook queue to resume incomplete rows."
            write_course_progress(
                {
                    "running": False,
                    "status": message,
                    "error": message,
                    "stop_requested": False,
                },
                append_log=message,
            )
            progress = read_course_progress()
    st.session_state.course_progress = max(0, min(100, int(progress.get("progress") or 0)))
    if progress.get("status"):
        st.session_state.course_status = str(progress["status"])
    st.session_state.course_running = bool(progress.get("running"))
    if progress.get("error"):
        st.session_state.course_error = str(progress["error"])
    for key, state_key in (
        ("audio_path", "course_audio_path"),
        ("transcript_path", "course_transcript_path"),
        ("summary_path", "course_summary_path"),
        ("ffmpeg_log_path", "course_ffmpeg_log_path"),
    ):
        value = progress.get(key)
        if value:
            st.session_state[state_key] = str(value)
    logs = progress.get("logs")
    if isinstance(logs, list):
        st.session_state.course_logs = [str(item) for item in logs[-MAX_PERSISTED_LOGS:]]


def drain_course_runner_events() -> None:
    """Apply pending background runner events to Streamlit session state."""
    sync_course_progress_from_file()
    event_queue = st.session_state.course_runner_events
    while not event_queue.empty():
        event = event_queue.get()
        if event.progress is not None:
            st.session_state.course_progress = max(0, min(100, event.progress))
        if event.message:
            st.session_state.course_status = event.message
            timestamp = datetime.now().astimezone().strftime("%H:%M:%S")
            st.session_state.course_logs.append(f"{timestamp}  {event.message}")

        if event.media:
            st.session_state.course_media = event.media
        if event.audio_path:
            st.session_state.course_audio_path = event.audio_path
        if event.transcript:
            st.session_state.course_transcript = event.transcript
        if event.transcript_path:
            st.session_state.course_transcript_path = event.transcript_path
        if event.summary:
            st.session_state.course_summary = event.summary
        if event.summary_path:
            st.session_state.course_summary_path = event.summary_path
        if event.error:
            st.session_state.course_error = event.error
            if event.kind == "error":
                st.session_state.course_running = False
        if event.kind == "done":
            st.session_state.course_running = False

    thread = st.session_state.course_runner_thread
    if st.session_state.course_running and thread and not thread.is_alive():
        st.session_state.course_running = False


def apply_app_theme() -> None:
    """Apply Streamlit CSS for a denser study-workspace interface."""
    st.markdown(
        """
        <style>
        :root {
            --sc-ink: #17212b;
            --sc-muted: #65717d;
            --sc-paper: #f7f3ea;
            --sc-panel: #fffaf0;
            --sc-teal: #0b6f6a;
            --sc-amber: #c7831a;
            --sc-red: #a5442f;
            --sc-border: #d8cdbb;
        }
        .stApp {
            background: var(--sc-paper);
            color: var(--sc-ink);
        }
        [data-testid="stHeader"] {
            background: rgba(247, 243, 234, 0.88);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1440px;
        }
        .sc-hero {
            border-top: 8px solid var(--sc-ink);
            border-bottom: 1px solid var(--sc-border);
            padding: 1.4rem 0 1.1rem;
            margin-bottom: 1.2rem;
        }
        .sc-eyebrow {
            color: var(--sc-teal);
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }
        .sc-title {
            color: var(--sc-ink);
            font-size: clamp(2.0rem, 4vw, 4.8rem);
            font-weight: 900;
            line-height: 0.95;
            margin: 0;
        }
        .sc-subtitle {
            color: var(--sc-muted);
            max-width: 820px;
            margin-top: 0.8rem;
            font-size: 1rem;
        }
        .sc-section-label {
            color: var(--sc-ink);
            font-size: 0.88rem;
            font-weight: 850;
            text-transform: uppercase;
            border-left: 5px solid var(--sc-red);
            padding-left: 0.65rem;
            margin: 1rem 0 0.6rem;
        }
        div[data-testid="stMetric"] {
            background: var(--sc-panel);
            border: 1px solid var(--sc-border);
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
        }
        div[data-testid="stTabs"] button {
            font-weight: 750;
        }
        .stButton button {
            border-radius: 8px;
            font-weight: 800;
        }
        .stDownloadButton button {
            border-radius: 8px;
            font-weight: 800;
        }
        textarea, input, div[data-baseweb="select"] > div {
            border-radius: 8px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_course_status_panel() -> None:
    """Show current pipeline status and generated file links."""
    durable_progress = read_course_progress()
    effective_running = st.session_state.course_running or bool(durable_progress.get("running"))
    stop_already_requested = course_stop_requested() or bool(durable_progress.get("stop_requested"))
    st.markdown('<div class="sc-section-label">Pipeline status</div>', unsafe_allow_html=True)
    st.progress(st.session_state.course_progress / 100)
    if st.session_state.course_error:
        st.error(st.session_state.course_error)
    elif effective_running:
        st.info(st.session_state.course_status)
    elif st.session_state.course_progress >= 100:
        st.success(st.session_state.course_status)
    else:
        st.caption(st.session_state.course_status)

    if effective_running:
        if st.button(
            "Stop After Current Step",
            disabled=stop_already_requested,
            use_container_width=True,
            help="Stops at the next safe checkpoint. Re-run the workbook queue later to resume incomplete rows.",
        ):
            request_course_stop()
            st.session_state.course_status = "Stop requested. Waiting for the current safe checkpoint."
            st.rerun()
        if stop_already_requested:
            st.caption("Stop requested. The runner will halt at the next safe checkpoint.")

    metric_cols = st.columns(3)
    with metric_cols[0]:
        st.metric("Progress", f"{st.session_state.course_progress}%")
    with metric_cols[1]:
        st.metric("Transcript", "Ready" if st.session_state.course_transcript_path else "Waiting")
    with metric_cols[2]:
        st.metric("Summary", "Ready" if st.session_state.course_summary_path else "Waiting")

    files = [
        ("Audio", st.session_state.course_audio_path),
        ("Transcript", st.session_state.course_transcript_path),
        ("Summary", st.session_state.course_summary_path),
        ("FFmpeg log", st.session_state.course_ffmpeg_log_path),
    ]
    existing_files = [(label, path) for label, path in files if path]
    if existing_files:
        with st.expander("Generated files", expanded=False):
            for label, path in existing_files:
                st.code(f"{label}: {path}", language=None)

    if st.session_state.course_logs:
        with st.expander("Progress log", expanded=st.session_state.course_running):
            st.text("\n".join(st.session_state.course_logs[-80:]))


def render_url_summary_tab() -> None:
    drain_course_runner_events()

    artifacts = list_course_artifacts()
    selected_artifact: Optional[CourseArtifact] = None
    run_mode = "Workbook viewed queue"
    workbook_rows: list[WorkbookCourseRow] = []
    workbook_path_text = "dba_study.xlsx"
    workbook_row_limit = 1
    include_downloaded_rows = False

    st.markdown('<div class="sc-section-label">Course workspace</div>', unsafe_allow_html=True)
    control_col, status_col = st.columns([1.25, 0.95], gap="large")

    with control_col:
        source_tab, model_tab, prompt_tab = st.tabs(["Source", "Models", "Summary Prompt"])

        with source_tab:
            workbook_exists = Path(workbook_path_text).exists()
            source_modes = ["Workbook viewed queue", "Manual URL capture"]
            if artifacts:
                source_modes.insert(1, "Resume from existing audio")
            default_source_index = 0 if workbook_exists else len(source_modes) - 1
            run_mode = st.radio(
                "Source mode",
                source_modes,
                index=default_source_index,
                horizontal=True,
                disabled=st.session_state.course_running,
            )

            if run_mode == "Workbook viewed queue":
                workbook_path_text = st.text_input(
                    "Workbook path",
                    value=workbook_path_text,
                    disabled=st.session_state.course_running,
                    help="Reads rows with viewed=Y from this workbook.",
                )
                include_downloaded_rows = st.checkbox(
                    "Include completed rows",
                    value=False,
                    disabled=st.session_state.course_running,
                    help="Leave off for normal use. Rows with audio but missing transcript/summary are still included for resume.",
                )
                try:
                    workbook_rows = load_workbook_course_rows(
                        Path(workbook_path_text),
                        include_downloaded=include_downloaded_rows,
                    )
                    if workbook_rows:
                        workbook_row_limit = st.number_input(
                            "Workbook rows to process",
                            min_value=1,
                            max_value=len(workbook_rows),
                            value=len(workbook_rows),
                            step=1,
                            disabled=st.session_state.course_running,
                            help="Processes matching viewed rows one by one from the top of the workbook.",
                        )
                        st.caption(
                            f"Ready: {len(workbook_rows)} viewed row(s) match the current filter. "
                            "Audio/transcript/summary files use course_name as the output stem."
                        )
                        with st.expander("Next workbook rows", expanded=False):
                            for row in workbook_rows[: min(10, int(workbook_row_limit))]:
                                audio_ready = workbook_audio_path(row).exists()
                                transcript_ready = workbook_audio_path(row).with_suffix(".txt").exists()
                                summary_ready = workbook_summary_path(row).exists()
                                status = (
                                    f"download={'Y' if is_yes(row.download) else 'empty'} | "
                                    f"audio={'Y' if audio_ready else 'N'} | "
                                    f"transcript={'Y' if transcript_ready else 'N'} | "
                                    f"summary={'Y' if summary_ready else 'N'}"
                                )
                                st.caption(f"Row {row.row_number}: {row.course_name} | {status}")
                    else:
                        st.warning("No rows currently match viewed=Y and the selected download filter.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not read workbook: {exc}")

            elif run_mode == "Resume from existing audio" and artifacts:
                selected_label = st.selectbox(
                    "Captured course audio",
                    [artifact.label for artifact in artifacts],
                    disabled=st.session_state.course_running,
                )
                selected_artifact = next(
                    artifact for artifact in artifacts if artifact.label == selected_label
                )
                st.caption("Resume skips browser capture and continues from the first missing file.")

            force_summary = False
            if selected_artifact and selected_artifact.summary_path.exists():
                force_summary = st.checkbox(
                    "Regenerate existing summary with the prompt below",
                    value=False,
                    disabled=st.session_state.course_running or run_mode != "Resume from existing audio",
                )

            course_urls_text = st.text_area(
                "Course page URLs",
                placeholder="https://example.com/path/to/course/video\nhttps://example.com/path/to/next/video",
                height=104,
                disabled=st.session_state.course_running or run_mode != "Manual URL capture",
                help="Paste one course page URL per line. Blank lines and lines starting with # are ignored.",
            )
            page_col, worker_col = st.columns(2)
            with page_col:
                pages_to_summarize = st.number_input(
                    "Pages to summarize",
                    min_value=1,
                    max_value=50,
                    value=1,
                    step=1,
                    disabled=st.session_state.course_running or run_mode != "Manual URL capture",
                    help="Only the first N URLs from the list are processed.",
                )
            with worker_col:
                parallel_audio_downloads = st.number_input(
                    "Parallel page workers",
                    min_value=1,
                    max_value=4,
                    value=2,
                    step=1,
                    disabled=st.session_state.course_running or run_mode != "Manual URL capture",
                    help="Runs multiple page capture/download/transcribe/summary pipelines at once. Use 1 if browser login is fragile.",
                )
            timeout_seconds = st.number_input(
                "Capture timeout seconds",
                min_value=30,
                max_value=1800,
                value=300,
                step=30,
                disabled=st.session_state.course_running,
            )

        with model_tab:
            transcription_backend_label = st.selectbox(
                "Transcription backend",
                ["MLX Whisper", "faster-whisper"],
                index=0,
                disabled=st.session_state.course_running,
            )
            transcription_backend = "mlx" if transcription_backend_label == "MLX Whisper" else "faster-whisper"
            if transcription_backend == "mlx":
                transcription_model = st.text_input(
                    "MLX Whisper model / HF repo",
                    value=DEFAULT_MLX_WHISPER_MODEL,
                    disabled=st.session_state.course_running,
                )
            else:
                transcription_model = st.selectbox(
                    "faster-whisper model",
                    ["tiny", "base", "small", "medium", "large-v2", "large-v3"],
                    index=0,
                    disabled=st.session_state.course_running,
                )

            lmstudio_url = st.text_input(
                "LM Studio URL",
                value=DEFAULT_LMSTUDIO_URL,
                disabled=st.session_state.course_running,
            )
            lmstudio_model = st.text_input(
                "LM Studio model override",
                value=DEFAULT_LMSTUDIO_MODEL,
                disabled=st.session_state.course_running,
                placeholder="Leave blank to use the currently loaded LM Studio model",
                help="The runner checks /v1/models before doing any expensive work.",
            )

        with prompt_tab:
            summary_prompt = st.text_area(
                "Summary prompt",
                value=DEFAULT_SUMMARY_PROMPT,
                height=320,
                disabled=st.session_state.course_running,
                help="Use {transcript} where the transcript should be inserted. If omitted, the transcript is appended.",
            )

        if run_mode == "Workbook viewed queue":
            button_label = "Run Workbook Queue"
        elif run_mode == "Resume from existing audio":
            button_label = "Resume Pipeline"
        else:
            button_label = "Run Full Pipeline"
        if st.button(button_label, disabled=st.session_state.course_running, use_container_width=True):
            existing_audio_path = (
                str(selected_artifact.audio_path)
                if run_mode == "Resume from existing audio" and selected_artifact
                else None
            )
            course_urls = parse_course_urls(course_urls_text)
            if run_mode == "Workbook viewed queue" and not workbook_rows:
                st.error("No workbook rows are ready to process.")
            elif run_mode == "Manual URL capture" and not course_urls:
                st.error("Paste at least one course page URL first.")
            elif run_mode == "Resume from existing audio" and not existing_audio_path:
                st.error("Select an existing audio file first.")
            elif not summary_prompt.strip():
                st.error("Enter a summary prompt first.")
            else:
                reset_course_runner_state()
                runner_kwargs = {
                    "event_queue": st.session_state.course_runner_events,
                    "timeout_seconds": int(timeout_seconds),
                    "transcription_backend": transcription_backend,
                    "transcription_model": transcription_model.strip(),
                    "lmstudio_url": lmstudio_url.strip(),
                    "lmstudio_model": lmstudio_model.strip(),
                    "summary_prompt": summary_prompt.strip(),
                }
                if run_mode == "Workbook viewed queue":
                    target = run_workbook_course_pipeline
                    runner_kwargs.update(
                        {
                            "workbook_path": workbook_path_text.strip(),
                            "row_limit": int(workbook_row_limit),
                            "include_downloaded": include_downloaded_rows,
                            "force_summary": False,
                        }
                    )
                elif existing_audio_path:
                    target = run_course_url_pipeline
                    runner_kwargs.update(
                        {
                            "course_url": "",
                            "existing_audio_path": existing_audio_path,
                            "force_summary": force_summary,
                        }
                    )
                else:
                    target = run_course_url_batch_pipeline
                    runner_kwargs.update(
                        {
                            "course_urls": course_urls,
                            "page_limit": int(pages_to_summarize),
                            "max_workers": int(parallel_audio_downloads),
                        }
                    )
                runner_thread = threading.Thread(
                    target=target,
                    kwargs=runner_kwargs,
                    daemon=True,
                )
                st.session_state.course_runner_thread = runner_thread
                st.session_state.course_running = True
                runner_thread.start()
                st.rerun()

    with status_col:
        render_course_status_panel()
        if artifacts:
            st.markdown('<div class="sc-section-label">Recent captures</div>', unsafe_allow_html=True)
            for artifact in artifacts[:5]:
                summary_flag = "Summary" if artifact.summary_path.exists() else "No summary"
                st.caption(f"{artifact.audio_path.name} | {artifact.status} | {summary_flag}")

    if st.session_state.course_media:
        with st.expander("Captured media stream", expanded=False):
            st.code(st.session_state.course_media.stream_url)
            st.caption(f"Referer: {st.session_state.course_media.referer}")
            key_status = "captured" if st.session_state.course_media.key_url else "not captured"
            st.caption(f"HLS key request: {key_status}")

    current_summary = st.session_state.course_summary
    current_summary_path = st.session_state.course_summary_path
    if not current_summary and selected_artifact and selected_artifact.summary_path.exists():
        current_summary = selected_artifact.summary_path.read_text(encoding="utf-8").strip()
        current_summary_path = str(selected_artifact.summary_path)

    current_transcript = st.session_state.course_transcript
    if not current_transcript and selected_artifact and selected_artifact.transcript_path.exists():
        current_transcript = selected_artifact.transcript_path.read_text(encoding="utf-8").strip()

    result_tab, transcript_tab = st.tabs(["Detailed Summary", "Transcript"])

    with result_tab:
        if current_summary:
            st.markdown('<div class="sc-section-label">Collected summary</div>', unsafe_allow_html=True)
            st.markdown(current_summary)
        else:
            st.info("Run or resume the pipeline to collect a detailed summary.")

    with transcript_tab:
        if current_transcript:
            st.text_area(
                "Transcript text",
                value=current_transcript,
                height=420,
            )
        else:
            st.caption("No transcript loaded in this session yet.")

    if st.session_state.course_running:
        time.sleep(1)
        st.rerun()


def render_live_transcription_tab() -> None:
    st.markdown('<div class="sc-section-label">Live transcription</div>', unsafe_allow_html=True)

    if sd is None:
        st.error(
            "Live Capture needs the `sounddevice` package. Install project dependencies with "
            "`pip install -r requirements.txt`, then restart Streamlit."
        )
        return

    device_options = build_device_list()
    if not device_options:
        st.error("No audio input devices found. Configure a loopback/virtual device and restart.")
        return

    device_label = st.selectbox("Input device", device_options, index=0)
    device_index = parse_device_index(device_label)

    if device_index is None:
        st.error("Could not parse selected device index.")
        return

    st.caption(f"Using device index: {device_index}")

    start_disabled = st.session_state.listening
    stop_disabled = not st.session_state.listening

    col_start, col_stop, col_test = st.columns(3)
    with col_start:
        if st.button("Start Listening", disabled=start_disabled, use_container_width=True):
            st.session_state.stop_event.clear()
            asr_model = load_asr_model("tiny")

            worker = threading.Thread(
                target=capture_and_translate_loop,
                args=(
                    st.session_state.stop_event,
                    device_index,
                    asr_model,
                    transcription_queue,
                ),
                daemon=True,
            )
            st.session_state.worker_thread = worker
            st.session_state.listening = True
            worker.start()

    with col_stop:
        if st.button("Stop Listening", disabled=stop_disabled, use_container_width=True):
            st.session_state.listening = False
            st.session_state.stop_event.set()

    with col_test:
        if st.button("Test 1 Chunk", use_container_width=True):
            try:
                asr_model = load_asr_model("tiny")
                text = capture_once(device_index=device_index, asr_model=asr_model)
                if text:
                    st.session_state.messages.append(text)
                    _log("Captured one chunk successfully.")
                else:
                    _log("Captured one chunk but transcription was empty.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"One-shot capture failed: {exc}")

    # Process any newly available transcription chunks from the background worker
    processed_any = False
    while not transcription_queue.empty():
        chunk = transcription_queue.get()
        st.session_state.messages.append(chunk.text)
        processed_any = True

    if not st.session_state.messages and not processed_any:
        st.info("Start listening to show local Whisper transcription here.")
    else:
        for message in st.session_state.messages:
            with st.chat_message("user"):
                st.markdown(f"**Whisper:** {message}")

    st.markdown("---")
    st.caption(
        "Tip: On macOS, tools like BlackHole or Loopback can route browser audio into a virtual input "
        "device that you select in the sidebar."
    )


def main() -> None:
    st.set_page_config(
        page_title="StudyCompanion",
        page_icon="💬",
        layout="wide",
    )

    init_session_state()
    apply_app_theme()

    st.markdown(
        """
        <section class="sc-hero">
            <div class="sc-eyebrow">Local course capture, transcript, detailed summary</div>
            <h1 class="sc-title">StudyCompanion</h1>
            <p class="sc-subtitle">
                Capture protected course audio you can access, transcribe it locally, summarize with LM Studio,
                and collect further-reading references for deeper study.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    url_tab, live_tab = st.tabs(["Course Workspace", "Live Capture"])
    with url_tab:
        render_url_summary_tab()
    with live_tab:
        render_live_transcription_tab()


# Global queue shared between worker thread and Streamlit app
transcription_queue: "queue.Queue[TranslationChunk]" = queue.Queue()


if __name__ == "__main__":
    main()
