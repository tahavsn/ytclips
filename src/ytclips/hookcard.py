"""Hook-Überschrift als Bild – mit farbigen Emojis.

libass (der Untertitel-Renderer von ffmpeg) kann keine Farb-Emojis zeichnen. Deshalb wird
die Überschrift mit Pillow als transparentes PNG gerendert (Text in der Untertitelschrift,
Emojis aus "Apple Color Emoji" bzw. "Noto Color Emoji") und beim Export mit Ein- und
Ausblendung über das Video gelegt.

Fehlt Pillow oder eine passende Schrift, gibt `render_card` None zurück – die Überschrift
kommt dann wie bisher (ohne Emojis) aus der ASS-Datei.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .config import HookTitleConfig, SubtitleConfig

log = logging.getLogger(__name__)

# Ein Emoji inkl. Hautton, Variation Selector und ZWJ-Sequenzen (👩‍💻) oder eine Flagge (🇩🇪)
_EMOJI_BASE = "[\U0001F000-\U0001FAFF☀-➿⌀-⏿⬀-⯿‼⁉™ℹ〰〽]"
_EMOJI_MOD = "(?:️|[\U0001F3FB-\U0001F3FF])*"
EMOJI = re.compile(
    f"(?:[\U0001F1E6-\U0001F1FF]{{2}}|{_EMOJI_BASE}{_EMOJI_MOD}(?:‍{_EMOJI_BASE}{_EMOJI_MOD})*)"
)

# Feste Bitmap-Größen der Farb-Emoji-Schriften (andere Größen lädt FreeType nicht)
_EMOJI_FONTS = [
    (Path("/System/Library/Fonts/Apple Color Emoji.ttc"), 160),
    (Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"), 109),
    (Path("/usr/share/fonts/noto/NotoColorEmoji.ttf"), 109),
    (Path("/usr/share/fonts/google-noto-emoji/NotoColorEmoji.ttf"), 109),
]
_SYSTEM_FONT_DIRS = [
    Path("/System/Library/Fonts"),
    Path("/System/Library/Fonts/Supplemental"),
    Path("/Library/Fonts"),
    Path.home() / "Library/Fonts",
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".fonts",
    Path.home() / ".local/share/fonts",
]
LINE_SPACING = 1.22  # Zeilenabstand (x Schriftgröße)
EMOJI_SCALE = 1.0  # Emoji-Höhe relativ zur Schriftgröße
_FONT_EXT = {".ttf", ".otf", ".ttc"}


@dataclass
class HookCard:
    """Fertig gerendertes Overlay: PNG in voller Videobreite, oben bei `y` platziert."""

    path: Path
    y: int
    duration: float
    fade_in: float
    fade_out: float


def split_emoji(text: str) -> list[tuple[str, bool]]:
    """Zerlegt Text in Abschnitte (text, ist_emoji)."""
    parts: list[tuple[str, bool]] = []
    pos = 0
    for m in EMOJI.finditer(text):
        if m.start() > pos:
            parts.append((text[pos : m.start()], False))
        parts.append((m.group(), True))
        pos = m.end()
    if pos < len(text):
        parts.append((text[pos:], False))
    return parts


# --------------------------------------------------------------------------- Schriften


def _font_names(path: Path) -> list[str]:
    """Alle Namen ("Familie", "Familie Stil") einer Schriftdatei (bei .ttc: aller Faces)."""
    from PIL import ImageFont

    names: list[str] = []
    for index in range(16):
        try:
            family, style = ImageFont.truetype(str(path), 10, index=index).getname()
        except OSError:
            break
        names.append(f"{family}|{style}|{index}")
        if path.suffix.lower() != ".ttc":
            break
    return names


def _score(family: str, style: str, wanted: str, bold: bool) -> int:
    """Wie gut passt eine Schrift zum gewünschten Namen? 0 = gar nicht."""
    wanted_l = wanted.lower()
    full = f"{family} {style}".lower()
    style_l = style.lower()
    if full == wanted_l:
        return 100
    if family.lower() != wanted_l:
        return 0
    if bold:
        return 90 if style_l == "bold" else 70 if "bold" in style_l or "black" in style_l else 40
    return 90 if style_l in ("regular", "normal", "book", "roman") else 40


@lru_cache(maxsize=32)
def find_font(family: str, bold: bool, fonts_dir: str | None = None) -> tuple[str, int] | None:
    """Sucht die Datei einer Schrift: (Pfad, Face-Index). Zuerst in `fonts_dir`, dann System."""
    dirs = [Path(fonts_dir)] if fonts_dir else []
    best: tuple[int, str, int] | None = None
    for directory in dirs:
        for p in directory.rglob("*") if directory.is_dir() else []:
            if p.suffix.lower() not in _FONT_EXT:
                continue
            for entry in _font_names(p):
                fam, style, idx = entry.split("|")
                s = _score(fam, style, family, bold)
                if s and (best is None or s > best[0]):
                    best = (s, str(p), int(idx))
    if best:
        return best[1], best[2]

    # fontconfig kennt die installierten Schriften am besten (Linux, Homebrew auf macOS)
    if shutil.which("fc-match"):
        pattern = f"{family}:bold" if bold else family
        try:
            out = subprocess.run(["fc-match", "-f", "%{file}|%{family}|%{index}", pattern],
                                 capture_output=True, text=True, timeout=10).stdout
            path, fams, idx = (out.split("|") + ["", "", "0"])[:3]
            if path and family.split()[0].lower() in fams.lower() and Path(path).is_file():
                return path, int(idx or 0)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    # Ohne fontconfig: Dateinamen in den Standardordnern durchsuchen
    key = family.lower().replace(" ", "")
    for directory in _SYSTEM_FONT_DIRS:
        if not directory.is_dir():
            continue
        for p in directory.rglob("*"):
            if p.suffix.lower() in _FONT_EXT and p.stem.lower().replace(" ", "").startswith(key):
                for entry in _font_names(p):
                    fam, style, idx = entry.split("|")
                    s = _score(fam, style, family, bold)
                    if s and (best is None or s > best[0]):
                        best = (s, str(p), int(idx))
    return (best[1], best[2]) if best else None


@lru_cache(maxsize=1)
def find_emoji_font() -> tuple[str, int] | None:
    """Farb-Emoji-Schrift und ihre Bitmap-Größe."""
    for path, size in _EMOJI_FONTS:
        if path.is_file():
            return str(path), size
    if shutil.which("fc-match"):
        try:
            out = subprocess.run(["fc-match", "-f", "%{file}", "emoji:color=true"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            if out and "emoji" in out.lower() and Path(out).is_file():
                return out, 160 if "apple" in out.lower() else 109
        except (OSError, subprocess.SubprocessError):
            pass
    return None


# --------------------------------------------------------------------------- Rendern


def _emoji_image(emoji: str, font_path: str, native: int, height: int):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_path, native)
    canvas = Image.new("RGBA", (native * 3, native * 2), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((native // 2, native // 2), emoji, font=font, embedded_color=True)
    box = canvas.getbbox()
    if box is None:
        return None
    glyph = canvas.crop(box)
    w = max(1, round(glyph.width * height / glyph.height))
    return glyph.resize((w, height), Image.LANCZOS)


def render_card(title: str, hook: HookTitleConfig, sub: SubtitleConfig, path: Path,
                width: int = 1080, duration: float | None = None) -> HookCard | None:
    """Rendert die Hook-Überschrift als PNG. None, wenn das nicht möglich ist (-> ASS-Fallback)."""
    from .subtitles import clean_title, hex_rgb, punctuate_title, wrap_title

    end = hook.duration if duration is None else min(hook.duration, duration)
    if end <= 0.05:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None

    font_file = find_font(hook.font or sub.font, hook.bold, str(sub.fonts_dir) if sub.fonts_dir else None)
    if font_file is None:
        log.info("Schrift '%s' nicht gefunden – Hook-Titel ohne Emojis.", hook.font or sub.font)
        return None
    emoji_font = find_emoji_font()

    text = punctuate_title(clean_title(title, keep_emoji=emoji_font is not None))
    if hook.uppercase:
        text = text.upper()
    if not text:
        return None
    # Für den Umbruch zählt ein Emoji wie ~2 Zeichen
    lines = wrap_title(text, hook.max_chars_per_line, hook.max_lines, measure=_visual_len)
    if not lines:
        return None

    pad = round(hook.box_padding)
    available = width - 2 * hook.margin_h

    def layout(size: int):
        font = ImageFont.truetype(font_file[0], size, index=font_file[1])
        emoji_h = round(size * EMOJI_SCALE)
        rows = []
        for line in lines:
            parts, line_w = [], 0.0
            for chunk, is_emoji in split_emoji(line):
                if is_emoji and emoji_font:
                    img = _emoji_image(chunk, emoji_font[0], emoji_font[1], emoji_h)
                    if img is not None:
                        parts.append((img, True))
                        line_w += img.width + size * 0.06
                        continue
                parts.append((chunk, False))
                line_w += font.getlength(chunk)
            rows.append((parts, round(line_w)))
        return font, rows

    size = hook.font_size
    font, rows = layout(size)
    widest = max(w for _, w in rows) + 2 * pad
    if widest > available:  # zu breit: Schrift verkleinern statt über den Rand laufen
        size = max(hook.font_size // 2, int(size * available / widest))
        font, rows = layout(size)

    line_h = round(size * LINE_SPACING)
    box_h = line_h + 2 * pad - round(size * 0.12)
    height = box_h + (len(rows) - 1) * line_h + 8
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    text_rgb = hex_rgb(hook.text_color)
    box_rgb = hex_rgb(hook.box_color)

    # Erst alle Flächen, dann der Text – überlappende Boxen sollen keine Schrift verdecken
    if hook.box:
        for i, (_, line_w) in enumerate(rows):
            top, x0 = i * line_h, (width - line_w) // 2
            draw.rounded_rectangle((x0 - pad, top, x0 + line_w + pad, top + box_h),
                                   radius=max(4, pad), fill=box_rgb + (255,))
    for i, (parts, line_w) in enumerate(rows):
        top = i * line_h
        x = (width - line_w) / 2
        mid = top + box_h // 2
        for part, is_emoji in parts:
            if is_emoji:
                img.alpha_composite(part, (round(x), round(mid - part.height / 2)))
                x += part.width + size * 0.06
            else:
                kwargs = {} if hook.box else {"stroke_width": 6, "stroke_fill": box_rgb + (255,)}
                draw.text((x, mid), part, font=font, fill=text_rgb + (255,), anchor="lm", **kwargs)
                x += font.getlength(part)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    # Die Box beginnt wie bei der ASS-Variante `box_padding` über dem Text
    return HookCard(path=path, y=max(0, hook.margin_v - pad), duration=end,
                    fade_in=hook.fade_in, fade_out=hook.fade_out)


def _visual_len(text: str) -> int:
    return len(EMOJI.sub("xx", text))
