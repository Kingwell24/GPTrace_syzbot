#!/usr/bin/env python3
"""Convert raw syzbot crash reports into GPTrace-style trace/asan inputs.

This adapter is intentionally lightweight: it does not change GPTrace's
embedding or clustering code, and instead produces two mirrored directories:

    <out>/traces/<relative report path>
    <out>/asan/<relative report path>

The generated trace files contain a normalized primary stack trace with
numbered frames ("#0 ..."), so GPTrace's existing duplicate-frame logic still
works. The generated asan files keep the sanitizer summary while dropping the
primary stack trace and obvious register/code dump noise.

Supported report families (best effort): KASAN, KMSAN, UBSAN, WARNING/INFO
reports as emitted on syzbot bug pages.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SEPARATOR_RE = re.compile(r"^={8,}\s*$")
REGISTER_RE = re.compile(r"^(?:RIP|RSP|RAX|RBX|RCX|RDX|RSI|RDI|RBP|R08|R09|R10|R11|R12|R13|R14|R15|ORIG_RAX|EFLAGS|FS|GS|CS|SS):")
CODE_RE = re.compile(r"^(?:Code:|PKRU:|Call Trace:|Call trace:|Allocated by task|Freed by task|Last potentially related work creation|Uninit was created at|Local variable description:)")
CPU_RE = re.compile(r"^(?:CPU:|Hardware name:|Modules linked in:)")
TASK_MARKER_RE = re.compile(r"^\s*</?TASK>\s*$")
FRAME_INDEX_RE = re.compile(r"^\s*#\d+\s+")
FUNC_OFFSET_RE = re.compile(r"\+0x[0-9a-fA-F]+(?:/0x[0-9a-fA-F]+)?")
SRC_LINE_RE = re.compile(r"(?P<path>(?:[A-Za-z0-9_.+-]+/)+[A-Za-z0-9_.+-]+):\d+")
INLINE_SPACES_RE = re.compile(r"\s+\[inline\]\s*$")
MULTISPACE_RE = re.compile(r"\s+")
HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+|\b[0-9a-fA-F]{8,}\b")

SEMANTIC_LINE_PREFIXES = (
    "BUG:",
    "KASAN:",
    "KMSAN:",
    "UBSAN:",
    "WARNING:",
    "INFO:",
    "general protection fault",
    "kernel BUG",
    "Read of size",
    "Write of size",
    "The buggy address belongs to",
    "which belongs to the cache",
    "The buggy address belongs to the object",
    "Memory state around the buggy address",
    "Bytes ",
    "page:",
    "slab:",
    "task:",
)

STOP_LINE_PREFIXES = (
    "RIP:",
    "Code:",
    "RSP:",
    "RAX:",
    "RBX:",
    "RCX:",
    "RDX:",
    "RSI:",
    "RDI:",
    "RBP:",
    "R08:",
    "R09:",
    "R10:",
    "R11:",
    "R12:",
    "R13:",
    "R14:",
    "R15:",
    "ORIG_RAX:",
    "EFLAGS:",
    "Allocated by task",
    "Freed by task",
    "Uninit was created at",
    "Local variable description:",
    "The buggy address belongs to",
    "Modules linked in:",
)


@dataclass
class ParsedReport:
    trace_lines: list[str]
    asan_summary: str
    sanitizer: str
    title: str


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def strip_noise_lines(lines: Iterable[str]) -> list[str]:
    out: list[str] = []
    last_blank = False
    for raw in lines:
        line = raw.rstrip()
        if not line:
            if not last_blank:
                out.append("")
            last_blank = True
            continue
        if SEPARATOR_RE.match(line):
            continue
        last_blank = False
        out.append(line)
    while out and not out[0]:
        out.pop(0)
    while out and not out[-1]:
        out.pop()
    return out


def sanitize_kind(text: str) -> str:
    for marker in ("KASAN", "KMSAN", "UBSAN", "KCSAN"):
        if marker in text:
            return marker
    if "general protection fault" in text:
        return "GPF"
    if "WARNING:" in text:
        return "WARNING"
    if "INFO:" in text:
        return "INFO"
    return "UNKNOWN"


def first_title_line(lines: list[str]) -> str:
    for line in lines:
        if line.startswith("BUG:") or line.startswith("WARNING:") or line.startswith("INFO:"):
            return line
    for line in lines[:5]:
        if line:
            return line
    return "unknown-report"


def normalize_summary_line(line: str) -> str:
    line = line.strip()
    line = FUNC_OFFSET_RE.sub("", line)
    line = SRC_LINE_RE.sub(lambda m: m.group("path"), line)
    line = MULTISPACE_RE.sub(" ", line).strip()
    return line


def is_frame_candidate(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if TASK_MARKER_RE.match(s):
        return False
    if SEPARATOR_RE.match(s):
        return False
    if CPU_RE.match(s) or REGISTER_RE.match(s):
        return False
    if s.startswith("<") and s.endswith(">"):
        return False
    if any(s.startswith(prefix) for prefix in STOP_LINE_PREFIXES):
        return False
    if s.startswith("BUG:") or s.startswith("WARNING:") or s.startswith("INFO:"):
        return False
    if s.startswith("Read of size") or s.startswith("Write of size"):
        return False
    if s.startswith("The buggy address belongs to") or s.startswith("which belongs to the cache"):
        return False
    # Heuristic: stack frames usually have a function token, optionally with
    # "+0x...", and often a source path or [inline].
    has_symbol = bool(re.match(r"^[A-Za-z0-9_.?]+(?:\+0x[0-9a-fA-F]+(?:/0x[0-9a-fA-F]+)?)?\b", s))
    has_path = "/" in s or "[inline]" in s
    has_arch_tail = s.startswith("entry_") or s.startswith("ret_from_")
    return has_symbol and (has_path or has_arch_tail)


def normalize_frame(line: str, index: int) -> str | None:
    s = line.strip()
    if not s or TASK_MARKER_RE.match(s):
        return None
    s = s.lstrip("?").strip()
    s = FRAME_INDEX_RE.sub("", s)
    s = MULTISPACE_RE.sub(" ", s).strip()

    parts = s.split(" ", 1)
    func = parts[0]
    rest = parts[1] if len(parts) > 1 else ""

    func = FUNC_OFFSET_RE.sub("", func)
    rest = FUNC_OFFSET_RE.sub("", rest)
    rest = SRC_LINE_RE.sub(lambda m: m.group("path"), rest)
    rest = INLINE_SPACES_RE.sub(" [inline]", rest)
    rest = MULTISPACE_RE.sub(" ", rest).strip()

    # Drop pure address/register tails that slipped through.
    if REGISTER_RE.match(func + ":"):
        return None

    normalized = f"#{index} {func}"
    if rest:
        normalized += f" {rest}"
    return normalized.strip()


def extract_trace_after_marker(lines: list[str], marker: str) -> list[str]:
    started = False
    raw_frames: list[str] = []
    blank_streak = 0
    for line in lines:
        if not started:
            if line.strip() == marker:
                started = True
            continue

        s = line.strip()
        if not s:
            blank_streak += 1
            if raw_frames and blank_streak >= 1:
                break
            continue

        blank_streak = 0
        if TASK_MARKER_RE.match(s):
            continue
        if any(s.startswith(prefix) for prefix in STOP_LINE_PREFIXES):
            break
        if is_frame_candidate(s):
            raw_frames.append(s)
            continue
        # After a valid frame sequence starts, stop when format changes.
        if raw_frames:
            break
    out: list[str] = []
    for idx, frame in enumerate(raw_frames):
        norm = normalize_frame(frame, idx)
        if norm:
            out.append(norm)
    return out


def extract_trace_without_marker(lines: list[str]) -> list[str]:
    # For KMSAN and some UBSAN reports the stack may follow immediately after
    # the initial BUG header lines instead of a dedicated "Call Trace:" marker.
    bug_tail = 0
    started = False
    raw_frames: list[str] = []
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("BUG:"):
            bug_tail = i + 1
            continue
        if i < bug_tail:
            continue
        if not started:
            if is_frame_candidate(s):
                started = True
                raw_frames.append(s)
            continue
        if not s:
            break
        if any(s.startswith(prefix) for prefix in STOP_LINE_PREFIXES):
            break
        if is_frame_candidate(s):
            raw_frames.append(s)
        else:
            break

    out: list[str] = []
    for idx, frame in enumerate(raw_frames):
        norm = normalize_frame(frame, idx)
        if norm:
            out.append(norm)
    return out


def collect_semantic_summary(lines: list[str]) -> str:
    summary: list[str] = []
    keep_headers = {
        "Allocated by task",
        "Freed by task",
        "Uninit was created at",
        "Last potentially related work creation",
        "Local variable description:",
        "The buggy address belongs to",
        "which belongs to the cache",
    }
    for raw in lines:
        s = raw.strip()
        if not s or SEPARATOR_RE.match(s):
            continue
        if CPU_RE.match(s) or REGISTER_RE.match(s) or CODE_RE.match(s):
            continue
        if TASK_MARKER_RE.match(s):
            continue
        if s in keep_headers or any(s.startswith(prefix) for prefix in keep_headers):
            summary.append(normalize_summary_line(s))
            continue
        if s.startswith("Call Trace:") or s.startswith("Call trace:"):
            continue
        if is_frame_candidate(s):
            continue
        if any(s.startswith(prefix) for prefix in SEMANTIC_LINE_PREFIXES):
            summary.append(normalize_summary_line(s))
            continue
        # Keep a few informative non-frame lines (e.g., task/process line in hung reports).
        if not HEX_ADDR_RE.search(s):
            summary.append(normalize_summary_line(s))

    deduped: list[str] = []
    seen: set[str] = set()
    for line in summary:
        if not line:
            continue
        if line not in seen:
            deduped.append(line)
            seen.add(line)
    return "\n".join(deduped)


def parse_report(text: str) -> ParsedReport:
    lines = strip_noise_lines(text.splitlines())
    sanitizer = sanitize_kind(text)
    title = first_title_line(lines)

    trace_lines = extract_trace_after_marker(lines, "Call Trace:")
    if not trace_lines:
        trace_lines = extract_trace_after_marker(lines, "Call trace:")
    if not trace_lines:
        trace_lines = extract_trace_without_marker(lines)

    asan_summary = collect_semantic_summary(lines)
    return ParsedReport(trace_lines=trace_lines, asan_summary=asan_summary, sanitizer=sanitizer, title=title)


def convert_one_file(src: Path, input_root: Path, out_root: Path) -> dict[str, object]:
    rel = src.relative_to(input_root)
    parsed = parse_report(read_text(src))

    trace_out = out_root / "traces" / rel
    asan_out = out_root / "asan" / rel
    trace_out.parent.mkdir(parents=True, exist_ok=True)
    asan_out.parent.mkdir(parents=True, exist_ok=True)

    trace_text = "\n".join(parsed.trace_lines).strip() + "\n"
    asan_text = parsed.asan_summary.strip() + "\n"

    trace_out.write_text(trace_text, encoding="utf-8")
    asan_out.write_text(asan_text, encoding="utf-8")

    return {
        "source": str(src),
        "trace": str(trace_out),
        "asan": str(asan_out),
        "frames": len(parsed.trace_lines),
        "sanitizer": parsed.sanitizer,
        "title": parsed.title,
    }


def find_input_files(root: Path) -> list[Path]:
    return sorted([p for p in root.rglob("*") if p.is_file()])


def main() -> None:
    parser = argparse.ArgumentParser(description="Adapt raw syzbot reports to GPTrace input directories")
    parser.add_argument("input", type=Path, help="Directory containing raw syzbot reports")
    parser.add_argument("--out", type=Path, required=True, help="Output directory root")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSONL manifest path")
    args = parser.parse_args()

    input_root = args.input.resolve()
    out_root = args.out.resolve()
    files = find_input_files(input_root)
    if not files:
        raise SystemExit(f"No files found below {input_root}")

    records = [convert_one_file(path, input_root, out_root) for path in files]

    manifest_path = args.manifest or (out_root / "manifest.jsonl")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Converted {len(records)} reports")
    print(f"Traces:   {out_root / 'traces'}")
    print(f"ASAN:     {out_root / 'asan'}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
