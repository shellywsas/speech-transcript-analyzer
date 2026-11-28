"""Analyze speech audio for tone, continuity, and pace, and annotate a transcript."""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
import sys
from pathlib import Path

DEFAULT_MODEL = "gemini-3.8-flash"

EXTENSION_TO_MIME = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/opus",
    ".m4a": "audio/m4a",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def detect_mime_type(audio_path: Path) -> str:
    """Return the audio MIME type based on file extension."""
    ext = audio_path.suffix.lower()
    if ext in EXTENSION_TO_MIME:
        return EXTENSION_TO_MIME[ext]
    guessed, _ = mimetypes.guess_type(str(audio_path))
    if guessed and guessed.startswith("audio/"):
        return guessed
    raise ValueError(
        f"Unsupported audio extension '{ext}'. Supported: {', '.join(EXTENSION_TO_MIME)}"
    )


def build_prompt(transcript: str | None, mode: str) -> str:
    """Build the Hebrew analysis prompt for the model."""
    mode_instructions = {
        "inline": (
            "החזר את המלל המלא כשליד או בתוך כל משפט/מקטע מופיעות הערות קצרות בסוגריים מרובעים, "
            "למשל: [00:04-00:09 | קצב: איטי | טון: מהוסס | התמשכות: הפסקה של ~1.5 שנ' לפני]."
        ),
        "notes": (
            "החזר רשימת הערות מסודרת לפי סדר השיחה. בכל סעיף צטט בקצרה את המילים הרלוונטיות מהמלל, "
            "ואחריהן פרט את הניתוח (חותמת זמן משוערת, טון, קצב, והתמשכות/הפסקות)."
        ),
        "both": (
            "החזר שני חלקים:\n"
            "1. **המלל עם ההערות משולבות בתוכו** (בסוגריים מרובעים ליד כל מקטע).\n"
            "2. **סיכום והערות למלל** — רשימת תובנות והערות מפורטות לפי מקטעים."
        ),
    }[mode]

    transcript_block = (
        f"להלן המלל הקיים של השיחה:\n\"\"\"\n{transcript.strip()}\n\"\"\""
        if transcript
        else "לא סופק מלל מראש — אנא תמלל את הדיבור במדויק והוסף לו את ההערות."
    )

    return (
        "אתה מומחה לניתוח דיבור ופרוזודיה (Prosody).\n"
        "האזן לקטע הדיבור המצורף ונתח אותו לפי שלושת הממדים הבאים:\n"
        "1. **טון (Tone / Intonation):** נימת הדיבור (בטוח, מהוסס, נרגש, כועס, רגוע, שואל/עולה, יורד, מונוטוני וכו').\n"
        "2. **התמשכות דיבור (Continuity & Pauses):** רציפות הדיבור, משך מקטעים, הפסקות/שתיקות בולטות, היסוסים או משיכת הברות.\n"
        "3. **קצב (Pace):** מהירות הדיבור (איטי, בינוני, מהיר, האצה או האטה פתאומית).\n\n"
        f"{transcript_block}\n\n"
        f"פורמט הפלט המבוקש:\n{mode_instructions}\n"
        "כתוב בעברית ברורה ותמציתית."
    )


def analyze_speech(
    audio_path: Path,
    transcript_path: Path | None = None,
    mode: str = "inline",
    model: str = DEFAULT_MODEL,
) -> str:
    """Send audio and optional transcript to Gemini and return the annotated analysis."""
    if not os.environ.get("GEMINI_API_KEY"):
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set. "
            "Get a key at https://aistudio.google.com/apikey"
        )

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    transcript_text: str | None = None
    if transcript_path is not None:
        if not transcript_path.is_file():
            raise FileNotFoundError(f"Transcript file not found: {transcript_path}")
        transcript_text = transcript_path.read_text(encoding="utf-8")

    mime_type = detect_mime_type(audio_path)
    audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    prompt = build_prompt(transcript_text, mode)

    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "Missing dependency 'google-genai'. Run: pip install -r requirements.txt"
        ) from exc

    client = genai.Client()
    interaction = client.interactions.create(
        model=model,
        input=[
            {"type": "text", "text": prompt},
            {"type": "audio", "data": audio_b64, "mime_type": mime_type},
        ],
    )
    return interaction.output_text or ""


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI arguments, or fall back to interactive prompts if none provided."""
    parser = argparse.ArgumentParser(
        description="Analyze speech audio for tone, continuity, and pace alongside a transcript."
    )
    parser.add_argument("--audio", type=Path, help="Path to the audio file (.wav, .mp3, .ogg, .m4a, etc.)")
    parser.add_argument("--transcript", type=Path, default=None, help="Optional path to transcript .txt file")
    parser.add_argument(
        "--mode",
        choices=["inline", "notes", "both"],
        default="inline",
        help="Output style: 'inline' (transcript + notes), 'notes' (separate notes), or 'both'",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save the output")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL})")
    args = parser.parse_args(argv)

    if args.audio is None:
        raw_audio = input("נתיב לקובץ האודיו (למשל recording.ogg): ").strip().strip('"')
        args.audio = Path(raw_audio)
        raw_transcript = input("נתיב לקובץ המלל (אופציונלי, לחצו Enter לדילוג): ").strip().strip('"')
        if raw_transcript:
            args.transcript = Path(raw_transcript)
        raw_mode = input("פורמט פלט [inline / notes / both] (ברירת מחדל inline): ").strip().lower()
        if raw_mode in {"inline", "notes", "both"}:
            args.mode = raw_mode

    return args


def main() -> int:
    args = parse_args(sys.argv[1:])
    result = analyze_speech(
        audio_path=args.audio,
        transcript_path=args.transcript,
        mode=args.mode,
        model=args.model,
    )
    print(result)
    if args.output is not None:
        args.output.write_text(result, encoding="utf-8")
        print(f"\nנשמר אל: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
