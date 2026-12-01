"""Schritt 6: ASS-Untertitel mit Wort-für-Wort-Highlighting (TikTok-Stil).

Die Wörter eines Clips werden zu "Seiten" (max. N Zeilen à M Zeichen) gruppiert.
Pro Wort entsteht ein Dialogue-Event, in dem genau dieses Wort hervorgehoben ist –
so springt das Highlight synchron zur Sprache von Wort zu Wort.

Zusätzlich kann der generierte Titel als Hook-Überschrift in den ersten Sekunden
oben im Bild eingeblendet werden. Normalerweise als Bild mit Farb-Emojis (siehe
`hookcard`); ohne Pillow/Schrift als eigener ASS-Style "Hook" (siehe `hook_event`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import HookTitleConfig, SubtitleConfig
from .models import Transcript, Word
from .transcribe import ends_sentence

# Wie lange eine Seite nach dem letzten Wort stehen bleibt (falls Platz bis zur nächsten)
HOLD_AFTER = 0.4


@dataclass
class Page:
    lines: list[list[Word]] = field(default_factory=list)

    @property
    def words(self) -> list[Word]:
        return [w for line in self.lines for w in line]

    @property
    def start(self) -> float:
        return self.lines[0][0].start

    @property
    def last_end(self) -> float:
        return self.lines[-1][-1].end


def hex_to_ass(color: str, alpha: int = 0) -> str:
    """'#RRGGBB' -> '&HAABBGGRR' (ASS speichert Farben als BGR, Alpha 00 = deckend)."""
    s = color.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Ungültige Farbe: {color!r}")
    r, g, b = s[0:2], s[2:4], s[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def hex_rgb(color: str) -> tuple[int, int, int]:
    """'#RRGGBB' -> (r, g, b)."""
    s = color.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Ungültige Farbe: {color!r}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def format_time(seconds: float) -> str:
    """Sekunden -> 'H:MM:SS.cc' (ASS nutzt Hundertstelsekunden)."""
    cs = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_text(text: str) -> str:
    """Verhindert, dass Wörter als ASS-Override-Tags interpretiert werden."""
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def clip_words(transcript: Transcript, start: float, end: float) -> list[Word]:
    """Wörter im Zeitfenster [start, end], relativ zum Clipbeginn."""
    out = []
    for w in transcript.words():
        mid = (w.start + w.end) / 2
        if start <= mid <= end:
            out.append(
                Word(
                    start=round(max(0.0, w.start - start), 3),
                    end=round(min(end - start, w.end - start), 3),
                    text=w.text,
                )
            )
    return out


def build_pages(words: list[Word], max_chars: int, max_lines: int, pause_break: float) -> list[Page]:
    """Gruppiert Wörter zu Seiten: Zeilen <= max_chars, Seiten <= max_lines.

    Neue Seite bei Satzende, längerer Sprechpause oder wenn die Seite voll ist.
    """
    pages: list[Page] = []
    page = Page()
    line: list[Word] = []

    def line_len(ws: list[Word]) -> int:
        return sum(len(w.text) for w in ws) + max(0, len(ws) - 1)

    def close_page() -> None:
        nonlocal page, line
        if line:
            page.lines.append(line)
        if page.lines:
            pages.append(page)
        page, line = Page(), []

    prev: Word | None = None
    for word in words:
        if prev is not None:
            sentence_end = ends_sentence(prev.text)
            if sentence_end or word.start - prev.end >= pause_break:
                close_page()
        if line and line_len(line + [word]) > max_chars:
            page.lines.append(line)
            line = []
            if len(page.lines) >= max_lines:
                close_page()
        line.append(word)
        prev = word
    close_page()
    return pages


def _style_line(cfg: SubtitleConfig) -> str:
    bold = -1 if cfg.bold else 0
    return (
        f"Style: Default,{cfg.font},{cfg.font_size},"
        f"{hex_to_ass(cfg.text_color)},{hex_to_ass(cfg.highlight_color)},"
        f"{hex_to_ass(cfg.outline_color)},{hex_to_ass('#000000', 0x80)},"
        f"{bold},0,0,0,100,100,0,0,1,{cfg.outline:g},{cfg.shadow:g},2,"
        f"{cfg.margin_h},{cfg.margin_h},{cfg.margin_v},1"
    )


def _page_text(page: Page, active: int, cfg: SubtitleConfig) -> str:
    color = hex_to_ass(cfg.highlight_color)
    scale = cfg.highlight_scale
    rendered_lines = []
    idx = 0
    for line in page.lines:
        parts = []
        for w in line:
            text = escape_text(w.text.upper() if cfg.uppercase else w.text)
            if idx == active:
                tags = f"\\1c{color}"
                if scale != 100:
                    tags += f"\\fscx{scale}\\fscy{scale}"
                parts.append(f"{{{tags}}}{text}{{\\r}}")
            else:
                parts.append(text)
            idx += 1
        rendered_lines.append(" ".join(parts))
    return "\\N".join(rendered_lines)


# --------------------------------------------------------------------------- Hook-Titel

# Emojis & Symbole, die gängige Schriften (Arial, Montserrat) nicht enthalten
_UNRENDERABLE = re.compile("[\U00010000-\U0010FFFF\u2600-\u27BF\uFE0F\u200D]")


# Fragewörter am Satzanfang (de/en) – für das automatische "?" am Titelende
_QUESTION_START = re.compile(
    r"^(warum|wieso|weshalb|weswegen|wie|was|wer|wen|wem|wessen|wo|woher|wohin|wann|welche[rsmn]?|"
    r"wozu|womit|wofür|worüber|ob|kann|kannst|können|könnte|ist|sind|bist|war|waren|wird|werden|"
    r"wirst|muss|musst|müssen|hat|hast|haben|darf|darfst|dürfen|soll|sollte|sollten|gibt|macht|"
    r"brauchen|brauchst|braucht|lohnt|stimmt|why|how|what|who|whom|whose|where|when|which|is|are|"
    r"was|were|can|could|do|does|did|should|would|will|has|have|had|may|might|must)\b",
    re.IGNORECASE,
)
_TRAILING_EMOJI = re.compile(r"(?:\s*[\U00010000-\U0010FFFF\u2600-\u27BF\u2300-\u23FF\u2B00-\u2BFF\uFE0F\u200D])+$")


def clean_title(text: str, keep_emoji: bool = False) -> str:
    """Entfernt (optional) Emojis, Anführungszeichen außen und doppelte Leerzeichen."""
    if not keep_emoji:
        text = _UNRENDERABLE.sub("", text)
    text = " ".join(text.split())
    return text.strip(" \"'„“”‚‘’«»")


def punctuate_title(text: str) -> str:
    """Sorgt für ein knackiges Satzzeichen am Ende: "?" bei Fragen, sonst "!".

    Steht schon "?", "!" oder "…" am Ende, bleibt alles, wie es ist; ein Punkt wird zum "!".
    Emojis am Ende bleiben hinter dem Satzzeichen ("Ist das echt? 🤔").
    """
    m = _TRAILING_EMOJI.search(text)
    body, tail = (text[: m.start()], text[m.start():]) if m else (text, "")
    body = body.rstrip()
    if not body or body[-1] in "?!…":
        return text
    if body.endswith("..."):
        return text
    body = body.rstrip(".:;,–- ")
    if not body:
        return text
    mark = "?" if _QUESTION_START.match(body) else "!"
    return body + mark + tail


def wrap_title(text: str, max_chars: int, max_lines: int, measure=len) -> list[str]:
    """Bricht den Titel in möglichst gleich lange Zeilen um.

    Gesucht wird die kleinste Zeilenzahl, bei der jede Zeile <= max_chars ist. Passt das
    nicht in max_lines Zeilen, werden die Zeilen länger (die Schrift wird dann beim
    Rendern verkleinert, siehe `hook_event`).
    """
    words = text.split()
    if not words:
        return []

    def greedy(width: int) -> list[str]:
        lines: list[str] = []
        for w in words:
            if lines and measure(lines[-1]) + 1 + measure(w) <= width:
                lines[-1] += " " + w
            else:
                lines.append(w)
        return lines

    total = measure(text)
    longest = max(measure(w) for w in words)
    lines_needed = min(max_lines, max(1, math.ceil(total / max_chars)))
    # Zielbreite für ausgeglichene Zeilen, dann so lange verbreitern, bis es passt
    width = max(longest, math.ceil(total / lines_needed))
    while len(lines := greedy(width)) > lines_needed:
        width += 1
    return lines


def _hook_style_line(hook: HookTitleConfig, sub: SubtitleConfig) -> str:
    bold = -1 if hook.bold else 0
    if hook.box:
        # BorderStyle 3: deckende Fläche in OutlineColour, Outline = Innenabstand
        border_style, outline_color, outline, shadow = 3, hook.box_color, hook.box_padding, 0
    else:
        border_style, outline_color, outline, shadow = 1, hook.box_color, 6, 2
    return (
        f"Style: Hook,{hook.font or sub.font},{hook.font_size},"
        f"{hex_to_ass(hook.text_color)},{hex_to_ass(hook.text_color)},"
        f"{hex_to_ass(outline_color)},{hex_to_ass('#000000', 0x80)},"
        f"{bold},0,0,0,100,100,0,0,{border_style},{outline:g},{shadow:g},8,"
        f"{hook.margin_h},{hook.margin_h},{hook.margin_v},1"
    )


def hook_event(title: str, hook: HookTitleConfig, width: int = 1080, duration: float | None = None) -> str | None:
    """Dialogue-Event für die Hook-Überschrift (oben mittig, mit Ein-/Ausblendung)."""
    text = punctuate_title(clean_title(title))
    if hook.uppercase:
        text = text.upper()
    lines = wrap_title(text, hook.max_chars_per_line, hook.max_lines)
    if not lines:
        return None
    end = hook.duration if duration is None else min(hook.duration, duration)
    if end <= 0.05:
        return None

    tags = f"\\fad({int(hook.fade_in * 1000)},{int(hook.fade_out * 1000)})"
    # Zu lange Zeilen: Schrift verkleinern statt über den Rand laufen
    available = width - 2 * hook.margin_h
    est_width = max(len(line) for line in lines) * hook.font_size * 0.58  # grobe Zeichenbreite
    if est_width > available:
        scale = max(50, int(available / est_width * 100))
        tags += f"\\fscx{scale}\\fscy{scale}"
    body = "\\N".join(escape_text(line) for line in lines)
    return f"Dialogue: 1,{format_time(0)},{format_time(end)},Hook,,0,0,0,,{{{tags}}}{body}"


# --------------------------------------------------------------------------- ASS-Datei


def render_ass(words: list[Word], cfg: SubtitleConfig, width: int = 1080, height: int = 1920,
               duration: float | None = None, title: str | None = None,
               hook: HookTitleConfig | None = None) -> str:
    """Erzeugt den kompletten Inhalt einer .ass-Datei.

    Mit `title` und aktivem `hook` wird zusätzlich die Hook-Überschrift eingeblendet.
    """
    pages = build_pages(words, cfg.max_chars_per_line, cfg.max_lines, cfg.pause_break)
    events: list[str] = []
    for p_idx, page in enumerate(pages):
        next_start = pages[p_idx + 1].start if p_idx + 1 < len(pages) else None
        page_end = page.last_end + HOLD_AFTER
        if next_start is not None:
            page_end = min(page_end, next_start)
        if duration is not None:
            page_end = min(page_end, duration)
        page_end = max(page_end, page.last_end)

        page_words = page.words
        for k, word in enumerate(page_words):
            start = page.start if k == 0 else word.start
            end = page_words[k + 1].start if k + 1 < len(page_words) else page_end
            if end - start < 0.01:
                continue
            events.append(
                f"Dialogue: 0,{format_time(start)},{format_time(end)},Default,,0,0,0,,{_page_text(page, k, cfg)}"
            )

    styles = [_style_line(cfg)]
    if title and hook is not None and hook.enabled:
        event = hook_event(title, hook, width, duration)
        if event is not None:
            styles.append(_hook_style_line(hook, cfg))
            events.insert(0, event)

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "YCbCr Matrix: TV.709",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            *styles,
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )
    return header + "\n" + "\n".join(events) + "\n"


def write_ass(path: Path, words: list[Word], cfg: SubtitleConfig, width: int, height: int,
              duration: float | None = None, title: str | None = None,
              hook: HookTitleConfig | None = None) -> Path:
    path.write_text(render_ass(words, cfg, width, height, duration, title, hook), encoding="utf-8")
    return path
