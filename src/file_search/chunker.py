from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "rrf_config.json"
)

PRESERVE_HYPHEN_PREFIXES = frozenset(
    {
        "anti",
        "co",
        "cross",
        "ex",
        "extra",
        "high",
        "inter",
        "long",
        "low",
        "mid",
        "multi",
        "non",
        "post",
        "pre",
        "re",
        "self",
        "semi",
        "short",
        "sub",
        "well",
    }
)

MIME_HEADER_RE = re.compile(
    r"(?i)^(?:message-id|mime-version|content-type|content-transfer-encoding|"
    r"x-from|x-to|x-cc|x-bcc|x-folder|x-origin|x-filename|return-path|"
    r"received|dkim-signature):[ \t]*.*$"
)
FORWARD_DIVIDER_RE = re.compile(
    r"(?i)^[ \t]*(?:-{2,}[ \t]*forwarded by.*|\d{1,2}:\d{2}(?::\d{2})?[ \t]*(?:am|pm)?[ \t]*-{3,}|"
    r"-{2,}[ \t]*original message[ \t]*-{2,}|"
    r"begin forwarded message:|on[ \t]+.+wrote:)[ \t]*$"
)
INLINE_ENVELOPE_RE = re.compile(
    r"^[ \t]*(?:(?:to|cc|bcc|from|sent|date|subject):[ \t]*.*|"
    r"please respond to[ \t]+.*|"
    r"-[ \t]*winmail\.dat[ \t]*)$",
    re.IGNORECASE,
)
SENDER_TIMESTAMP_RE = re.compile(
    r"^[ \t]*.{2,100}[ \t]+on[ \t]+\d{1,2}/\d{1,2}/\d{2,4}[ \t]+\d{1,2}:\d{2}(?::\d{2})?[ \t]*(?:AM|PM)?[ \t]*$",
    re.IGNORECASE,
)
QUOTE_LINE_RE = re.compile(r"^[ \t]*>+[ \t]?(.*)$")
DEHYPHENATE_RE = re.compile(r"([A-Za-z]{2,})-\r?\n[ \t]*([a-z]{2,})")
STANDALONE_PAGE_NUM_RE = re.compile(
    r"(?i)^[ \t]*(?:page[ \t]+[0-9]+(?:[ \t]+of[ \t]+[0-9]+)?|"
    r"[-–—]?[ \t]*[0-9]{1,4}[ \t]*[-–—]?)[ \t]*$"
)
DIGIT_RE = re.compile(r"[0-9]+")
TABLE_BORDER_RE = re.compile(r"^[ \t]*[+|─━═┌┐└┘├┤┬┴┼╔╗╚╝╠╣╦╩╬\-=]{3,}[ \t]*$")
DOT_LEADER_RE = re.compile(r"[ \t]*(?:\.[ \t]*){4,}")
COLUMN_GAP_RE = re.compile(r"[ \t]{3,}|\t+")
PIPE_BORDER_RE = re.compile(r"^[ \t]*[|│┃][ \t]*|[ \t]*[|│┃][ \t]*$")
PIPE_SEP_RE = re.compile(r"[ \t]*[|│┃][ \t]*")
TRAILING_SPACE_RE = re.compile(r"[ \t]+$", re.MULTILINE)
EXCESS_BLANK_RE = re.compile(r"\n{3,}")

MD_HEADING_RE = re.compile(r"^(#{1,4})[ \t]+(.+?)[ \t]*$")
NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?:NOTE|Note|ITEM|Item|SECTION|Section)[ \t]+\d+[A-Za-z]?(?:[ \t]*[-–—.:][ \t]*.*)?|"
    r"(?:\(\s*\d+\s*\)|\d+\.\d+(?:\.\d+)?[.)]?|\d+[.)])[ \t]+[A-Z][^\n]{1,88})$"
)
ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 &/,\-'’()]{2,78}:?$")


@dataclass(frozen=True)
class ChunkingConfig:
    max_chars: int = 900
    overlap_chars: int = 150
    min_chunk_chars: int = 40
    respect_headings: bool = True

    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> ChunkingConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = payload.get("chunking", {})
        return cls(
            max_chars=int(cfg.get("max_chars", 900)),
            overlap_chars=int(cfg.get("overlap_chars", 150)),
            min_chunk_chars=int(cfg.get("min_chunk_chars", 40)),
            respect_headings=bool(cfg.get("respect_headings", True)),
        )


@dataclass(frozen=True)
class SanitizedDocument:
    doc_id: str
    source: str
    title: str
    category: str
    raw_bytes: int
    clean_bytes: int
    cleaned_text: str


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    chunk_index: int
    title: str
    heading_path: str
    text: str
    token_estimate: int


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _header_footer_key(line: str) -> str:
    collapsed = " ".join(line.strip().split())
    return DIGIT_RE.sub("#", collapsed).casefold()


def strip_repeated_headers_footers(
    pages: list[str],
    *,
    top_window: int = 2,
    bottom_window: int = 2,
    min_occurrences: int = 2,
    min_ratio: float = 0.5,
    max_line_length: int = 120,
) -> list[str]:
    if not pages:
        return []
    normalized_pages = [_normalize_newlines(p) for p in pages]
    page_lines = [p.split("\n") for p in normalized_pages]

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    for lines in page_lines:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        top_counts.update(
            {
                _header_footer_key(ln)
                for ln in non_empty[:top_window]
                if len(ln) <= max_line_length
            }
        )
        bottom_counts.update(
            {
                _header_footer_key(ln)
                for ln in non_empty[-bottom_window:]
                if len(ln) <= max_line_length
            }
        )

    num_pages = len(page_lines)
    min_hits = max(min_occurrences, math.ceil(num_pages * min_ratio))
    repeated_top = (
        {k for k, cnt in top_counts.items() if cnt >= min_hits}
        if num_pages >= min_occurrences
        else set()
    )
    repeated_bottom = (
        {k for k, cnt in bottom_counts.items() if cnt >= min_hits}
        if num_pages >= min_occurrences
        else set()
    )

    cleaned_pages: list[str] = []
    for lines in page_lines:
        non_empty_idx = [i for i, ln in enumerate(lines) if ln.strip()]
        top_zone = set(non_empty_idx[:top_window])
        bottom_zone = set(non_empty_idx[-bottom_window:])
        kept: list[str] = []
        for idx, ln in enumerate(lines):
            stripped = ln.strip()
            if not stripped:
                kept.append(ln)
                continue
            key = _header_footer_key(stripped)
            in_top = idx in top_zone
            in_bottom = idx in bottom_zone
            if in_top and key in repeated_top:
                continue
            if in_bottom and key in repeated_bottom:
                continue
            if (in_top or in_bottom) and STANDALONE_PAGE_NUM_RE.match(stripped):
                continue
            kept.append(ln)
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def strip_email_noise(text: str, *, truncate_replies: bool = False) -> str:
    unquoted_lines: list[str] = []
    quoted_unwrapped: list[str] = []
    has_substantive_unquoted = False
    skip_continuation_header = False

    for line in _normalize_newlines(text).split("\n"):
        if skip_continuation_header:
            if line.startswith((" ", "\t")) and "@" in line:
                continue
            skip_continuation_header = False

        if MIME_HEADER_RE.match(line):
            continue

        if FORWARD_DIVIDER_RE.match(line):
            if truncate_replies and has_substantive_unquoted:
                break
            continue

        if INLINE_ENVELOPE_RE.match(line) or SENDER_TIMESTAMP_RE.match(line):
            if line.lstrip().lower().startswith(("to:", "cc:", "bcc:")):
                skip_continuation_header = True
            continue

        quote_match = QUOTE_LINE_RE.match(line)
        if quote_match:
            inner = quote_match.group(1)
            if not INLINE_ENVELOPE_RE.match(inner):
                quoted_unwrapped.append(inner)
            continue

        unquoted_lines.append(line)
        alpha_count = sum(1 for ch in line if ch.isalpha())
        if alpha_count >= 20:
            has_substantive_unquoted = True

    if has_substantive_unquoted:
        return "\n".join(unquoted_lines)
    if quoted_unwrapped:
        combined = [ln for ln in unquoted_lines if ln.strip()] + quoted_unwrapped
        return "\n".join(combined)
    return "\n".join(unquoted_lines)


def dehyphenate_line_wraps(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        prefix = match.group(1)
        suffix = match.group(2)
        if prefix.lower() in PRESERVE_HYPHEN_PREFIXES:
            return f"{prefix}-{suffix}"
        return f"{prefix}{suffix}"

    return DEHYPHENATE_RE.sub(_replace, _normalize_newlines(text))


def normalize_tables(text: str) -> str:
    cleaned_lines: list[str] = []
    for raw_line in _normalize_newlines(text).split("\n"):
        if TABLE_BORDER_RE.match(raw_line):
            continue
        line = DOT_LEADER_RE.sub(" | ", raw_line)
        if "|" in line or "│" in line or "┃" in line:
            stripped = PIPE_BORDER_RE.sub("", line).strip()
            if not stripped:
                continue
            line = PIPE_SEP_RE.sub(" | ", stripped)
        elif COLUMN_GAP_RE.search(line.strip()):
            cells = [c.strip() for c in COLUMN_GAP_RE.split(line.strip()) if c.strip()]
            line = " | ".join(cells)
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def collapse_whitespace(text: str) -> str:
    normalized = TRAILING_SPACE_RE.sub("", _normalize_newlines(text))
    normalized = EXCESS_BLANK_RE.sub("\n\n", normalized)
    return normalized.strip()


def sanitize_office_text(
    text: str = "",
    *,
    pages: list[str] | None = None,
    truncate_replies: bool = False,
) -> str:
    if pages is not None:
        cleaned_pages = strip_repeated_headers_footers(pages)
        current = "\n\n".join(p.strip() for p in cleaned_pages if p.strip())
    elif "\f" in text:
        cleaned_pages = strip_repeated_headers_footers(text.split("\f"))
        current = "\n\n".join(p.strip() for p in cleaned_pages if p.strip())
    else:
        cleaned_pages = strip_repeated_headers_footers([text])
        current = cleaned_pages[0] if cleaned_pages else ""

    current = strip_email_noise(current, truncate_replies=truncate_replies)
    current = dehyphenate_line_wraps(current)
    current = normalize_tables(current)
    current = collapse_whitespace(current)
    return current


def _classify_heading(line: str) -> tuple[int, str] | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 90 or "|" in stripped:
        return None

    md_match = MD_HEADING_RE.match(stripped)
    if md_match:
        level = min(len(md_match.group(1)), 3)
        return level, md_match.group(2).strip().rstrip(":")

    alpha_chars = sum(1 for ch in stripped if ch.isalpha())
    if alpha_chars < 3:
        return None

    if NUMBERED_HEADING_RE.match(stripped):
        has_sub_dot = bool(re.match(r"^\d+\.\d+", stripped))
        return (3 if has_sub_dot else 2), stripped.rstrip(":").strip()

    if ALL_CAPS_HEADING_RE.match(stripped) and stripped == stripped.upper():
        return 1, stripped.rstrip(":").strip()

    return None


def _split_text_with_overlap(
    text: str,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    step_floor = max(1, max_chars - max(0, overlap_chars))
    pieces: list[str] = []
    start = 0
    total = len(cleaned)

    while start < total:
        end = min(total, start + max_chars)
        if end < total:
            window = cleaned[start:end]
            cut = -1
            for sep in ("\n\n", "\n", ". ", "; ", ", ", " "):
                pos = window.rfind(sep)
                if pos >= max_chars // 3:
                    cut = pos + (len(sep) if sep in (". ", "; ", ", ") else 0)
                    break
            if cut > 0:
                end = start + cut

        chunk_str = cleaned[start:end].strip()
        if chunk_str and (not pieces or chunk_str != pieces[-1]):
            pieces.append(chunk_str)

        if end >= total:
            break

        next_start = max(start + step_floor, end - overlap_chars)
        while next_start < total and next_start > start and cleaned[next_start - 1].isalnum() and cleaned[next_start].isalnum():
            next_start += 1
        start = next_start

    return pieces


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, round(len(text.encode("utf-8")) / 4.0))


def chunk_document(
    *,
    doc_id: str,
    title: str,
    cleaned_text: str,
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    cfg = config or ChunkingConfig()
    body = cleaned_text.strip()
    if not body:
        fallback = title.strip()
        if not fallback:
            return []
        return [
            DocumentChunk(
                doc_id=doc_id,
                chunk_index=0,
                title=title.strip(),
                heading_path="",
                text=fallback,
                token_estimate=estimate_tokens(fallback),
            )
        ]

    if not cfg.respect_headings:
        raw_slices = _split_text_with_overlap(
            body,
            max_chars=cfg.max_chars,
            overlap_chars=cfg.overlap_chars,
        )
        return [
            DocumentChunk(
                doc_id=doc_id,
                chunk_index=idx,
                title=title.strip(),
                heading_path="",
                text=piece,
                token_estimate=estimate_tokens(piece),
            )
            for idx, piece in enumerate(raw_slices)
        ]

    sections: list[tuple[str, str]] = []
    heading_stack: dict[int, str] = {}
    active_lines: list[str] = []
    current_path = ""

    for line in body.split("\n"):
        heading = _classify_heading(line)
        if heading is not None:
            joined = "\n".join(active_lines).strip()
            if joined:
                sections.append((current_path, joined))
                active_lines = []
            level, label = heading
            for existing_level in list(heading_stack.keys()):
                if existing_level >= level:
                    del heading_stack[existing_level]
            heading_stack[level] = label
            current_path = " > ".join(
                heading_stack[lvl] for lvl in sorted(heading_stack.keys())
            )
        else:
            active_lines.append(line)

    trailing = "\n".join(active_lines).strip()
    if trailing:
        sections.append((current_path, trailing))
    elif current_path and not sections:
        sections.append((current_path, current_path))

    merged_sections: list[tuple[str, str]] = []
    for path_str, sec_text in sections:
        if (
            merged_sections
            and len(sec_text) < cfg.min_chunk_chars
            and len(merged_sections[-1][1]) + len(sec_text) + 2 <= cfg.max_chars
        ):
            prev_path, prev_text = merged_sections[-1]
            combined_path = prev_path or path_str
            merged_sections[-1] = (combined_path, f"{prev_text}\n{sec_text}")
        else:
            merged_sections.append((path_str, sec_text))

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for path_str, sec_text in merged_sections:
        slices = _split_text_with_overlap(
            sec_text,
            max_chars=cfg.max_chars,
            overlap_chars=cfg.overlap_chars,
        )
        for piece in slices:
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    chunk_index=chunk_idx,
                    title=title.strip(),
                    heading_path=path_str,
                    text=piece,
                    token_estimate=estimate_tokens(piece),
                )
            )
            chunk_idx += 1

    return chunks
