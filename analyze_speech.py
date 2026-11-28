"""Local speech analyzer (no API key required).

Analyzes an audio recording for tone (pitch/energy), speech continuity/pauses,
and speaking pace, and pairs the annotations with an existing transcript.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SpeechSegment:
    """Acoustic measurements for a single continuous speech segment."""

    index: int
    start_sec: float
    end_sec: float
    pause_before_sec: float
    median_pitch_hz: float | None
    pitch_trend: str
    rms_energy: float
    syllables_per_sec: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def merge_close_intervals(
    intervals: list[tuple[int, int]], min_gap_samples: int
) -> list[tuple[int, int]]:
    """Merge speech intervals separated by very short gaps (e.g. brief consonant closures)."""
    if not intervals:
        return []
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end < min_gap_samples:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def split_transcript(text: str) -> list[str]:
    """Split transcript into non-empty lines or sentences."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        return lines
    # If the transcript is a single paragraph, split by sentence punctuation.
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def analyze_audio_acoustics(audio_path: Path) -> tuple[float, list[SpeechSegment]]:
    """Load audio locally and extract pitch, continuity/pauses, and pace per segment."""
    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "חסרות ספריות נדרשות. הריצו: pip install -r requirements.txt"
        ) from exc

    if not audio_path.is_file():
        raise FileNotFoundError(f"קובץ האודיו לא נמצא: {audio_path}")

    sr = 16000
    y, sr = librosa.load(str(audio_path), sr=sr, mono=True)
    total_duration = float(len(y) / sr)

    raw_intervals = librosa.effects.split(y, top_db=25, frame_length=1024, hop_length=256)
    intervals = merge_close_intervals(
        [(int(s), int(e)) for s, e in raw_intervals],
        min_gap_samples=int(0.25 * sr),
    )

    # Filter out tiny noise blips shorter than 0.25 seconds.
    intervals = [(s, e) for s, e in intervals if (e - s) >= int(0.25 * sr)]
    if not intervals:
        return total_duration, []

    segments: list[SpeechSegment] = []
    prev_end_sec = 0.0

    for idx, (start_sample, end_sample) in enumerate(intervals, start=1):
        seg_y = y[start_sample:end_sample]
        start_sec = start_sample / sr
        end_sec = end_sample / sr
        duration = max(0.01, end_sec - start_sec)
        pause_before = max(0.0, start_sec - prev_end_sec)
        prev_end_sec = end_sec

        # Estimate pitch (F0) using YIN and keep realistic human speech frequencies.
        f0 = librosa.yin(seg_y, fmin=75, fmax=400, sr=sr)
        valid_f0 = f0[(f0 > 80) & (f0 < 380)]

        median_pitch: float | None = None
        pitch_trend = "יציב"
        if len(valid_f0) >= 4:
            median_pitch = float(np.median(valid_f0))
            half = len(valid_f0) // 2
            first_half = float(np.median(valid_f0[:half]))
            second_half = float(np.median(valid_f0[half:]))
            ratio = (second_half - first_half) / max(first_half, 1.0)
            if ratio > 0.08:
                pitch_trend = "עולה בסוף"
            elif ratio < -0.08:
                pitch_trend = "יורד בסוף"

        rms_energy = float(np.sqrt(np.mean(seg_y**2)))

        # Estimate syllable rate via onset peaks.
        onset_env = librosa.onset.onset_strength(y=seg_y, sr=sr)
        onsets = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr, backtrack=False
        )
        syllables_per_sec = float(len(onsets) / duration)

        segments.append(
            SpeechSegment(
                index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                pause_before_sec=pause_before,
                median_pitch_hz=median_pitch,
                pitch_trend=pitch_trend,
                rms_energy=rms_energy,
                syllables_per_sec=syllables_per_sec,
            )
        )

    return total_duration, segments


def describe_segment(
    seg: SpeechSegment,
    global_median_pitch: float | None,
    global_median_rms: float,
    global_median_rate: float,
) -> str:
    """Build a concise Hebrew annotation string for one speech segment."""
    # Tone description
    tone_parts = []
    if seg.median_pitch_hz is not None and global_median_pitch:
        pitch_diff = (seg.median_pitch_hz - global_median_pitch) / global_median_pitch
        if pitch_diff > 0.10:
            tone_parts.append("גבוה יחסית")
        elif pitch_diff < -0.10:
            tone_parts.append("נמוך יחסית")
        else:
            tone_parts.append("רגיל")
    tone_parts.append(seg.pitch_trend)

    if seg.rms_energy > global_median_rms * 1.35:
        tone_parts.append("עוצמה מודגשת")
    elif seg.rms_energy < global_median_rms * 0.65:
        tone_parts.append("עוצמה חלשה")
    tone_str = ", ".join(tone_parts)

    # Pace description
    if seg.syllables_per_sec > max(4.8, global_median_rate * 1.2):
        pace_str = f"מהיר (~{seg.syllables_per_sec:.1f} הברות/שנ')"
    elif seg.syllables_per_sec < min(2.4, global_median_rate * 0.8):
        pace_str = f"איטי (~{seg.syllables_per_sec:.1f} הברות/שנ')"
    else:
        pace_str = f"בינוני (~{seg.syllables_per_sec:.1f} הברות/שנ')"

    # Continuity & pause description
    if seg.pause_before_sec >= 0.5:
        continuity_str = f"משך {seg.duration_sec:.1f} שנ', הפסקה של {seg.pause_before_sec:.1f} שנ' לפני"
    else:
        continuity_str = f"משך {seg.duration_sec:.1f} שנ' (רציף)"

    time_range = f"{format_timestamp(seg.start_sec)}-{format_timestamp(seg.end_sec)}"
    return f"[{time_range} | טון: {tone_str} | קצב: {pace_str} | התמשכות: {continuity_str}]"


def map_transcript_to_segments(
    lines: list[str], segments: list[SpeechSegment]
) -> list[tuple[SpeechSegment, str]]:
    """Pair detected speech segments with transcript lines proportionally."""
    if not segments:
        return []
    if not lines:
        return [(seg, f"(קטע דיבור {seg.index})") for seg in segments]

    paired: list[tuple[SpeechSegment, str]] = []
    if len(lines) <= len(segments):
        # Distribute segments across lines.
        for i, seg in enumerate(segments):
            line_idx = min(len(lines) - 1, int(i * len(lines) / len(segments)))
            paired.append((seg, lines[line_idx]))
    else:
        # More lines than segments: group lines onto segments.
        for i, line in enumerate(lines):
            seg_idx = min(len(segments) - 1, int(i * len(segments) / len(lines)))
            paired.append((segments[seg_idx], line))
    return paired


def build_report(
    total_duration: float,
    segments: list[SpeechSegment],
    transcript_text: str | None,
    mode: str,
) -> str:
    """Format the final Hebrew analysis report."""
    import numpy as np

    if not segments:
        return "לא זוהה דיבור ברור בקובץ האודיו."

    pitches = [s.median_pitch_hz for s in segments if s.median_pitch_hz is not None]
    global_pitch = float(np.median(pitches)) if pitches else None
    global_rms = float(np.median([s.rms_energy for s in segments]))
    global_rate = float(np.median([s.syllables_per_sec for s in segments]))

    total_speech = sum(s.duration_sec for s in segments)
    speech_pct = (total_speech / total_duration * 100) if total_duration > 0 else 0.0

    summary = (
        f"=== סיכום כללי ===\n"
        f"אורך הקלטה: {total_duration:.1f} שנ' | זמן דיבור נטו: {total_speech:.1f} שנ' ({speech_pct:.0f}%)\n"
        f"מספר מקטעי דיבור שזוהו: {len(segments)} | קצב חציוני: ~{global_rate:.1f} הברות/שנ'\n"
    )

    lines = split_transcript(transcript_text) if transcript_text else []
    paired = map_transcript_to_segments(lines, segments)

    inline_blocks = []
    notes_blocks = []
    for idx, (seg, text) in enumerate(paired, start=1):
        note = describe_segment(seg, global_pitch, global_rms, global_rate)
        inline_blocks.append(f"{note}\n{text}")
        notes_blocks.append(f"{idx}. \"{text}\"\n   -> {note}")

    if mode == "inline":
        return f"{summary}\n=== המלל עם ההערות ===\n\n" + "\n\n".join(inline_blocks)
    if mode == "notes":
        return f"{summary}\n=== הערות למלל ===\n\n" + "\n\n".join(notes_blocks)
    return (
        f"{summary}\n=== המלל עם ההערות ===\n\n"
        + "\n\n".join(inline_blocks)
        + "\n\n=== הערות למלל ===\n\n"
        + "\n\n".join(notes_blocks)
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI arguments, or prompt interactively if none are provided."""
    parser = argparse.ArgumentParser(
        description="Analyze speech audio locally (no API key) for tone, continuity, and pace."
    )
    parser.add_argument("--audio", type=Path, help="Path to audio file (.wav, .mp3, .ogg, .m4a)")
    parser.add_argument("--transcript", type=Path, default=None, help="Optional path to transcript .txt file")
    parser.add_argument(
        "--mode",
        choices=["inline", "notes", "both"],
        default="inline",
        help="Output style: 'inline', 'notes', or 'both'",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save the output")
    args = parser.parse_args(argv)

    if args.audio is None:
        raw_audio = input("נתיב לקובץ האודיו (למשל recording.wav): ").strip().strip('"')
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
    transcript_text = (
        args.transcript.read_text(encoding="utf-8") if args.transcript else None
    )
    total_duration, segments = analyze_audio_acoustics(args.audio)
    report = build_report(total_duration, segments, transcript_text, args.mode)
    print(report)
    if args.output is not None:
        args.output.write_text(report, encoding="utf-8")
        print(f"\nנשמר אל: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
