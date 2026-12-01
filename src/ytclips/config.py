"""Konfiguration: Defaults < config.yaml < CLI-Optionen. Secrets kommen aus .env."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from .errors import YtclipsError

log = logging.getLogger(__name__)

DEFAULT_CONFIG_FILES = ("config.yaml", "config.yml")


def check_hex(v: str) -> str:
    """Prüft eine Farbe im Format #RRGGBB und normalisiert sie auf Großbuchstaben."""
    s = v.lstrip("#")
    if len(s) != 6 or any(c not in "0123456789abcdefABCDEF" for c in s):
        raise ValueError(f"Farbe muss im Format #RRGGBB angegeben werden, nicht {v!r}")
    return "#" + s.upper()


class DownloadConfig(BaseModel):
    # "default" = Standard-Clients von yt-dlp; "web_embedded" hilft gegen die Bot-Sperre
    player_clients: list[str] = ["default", "web_embedded"]
    cookies_file: Path | None = None
    cookies_from_browser: str | None = None  # z. B. "firefox", "chrome"


class WhisperConfig(BaseModel):
    model: str = "large-v3"
    device: str = "auto"
    compute_type: str = "auto"
    beam_size: int = 5
    vad_filter: bool = True


class LLMConfig(BaseModel):
    model: str = "claude-opus-5-5"
    translate_effort: str = "medium"
    select_effort: str = "high"
    # Segmente pro Übersetzungsanfrage
    translate_batch_size: int = 80


class ClipConfig(BaseModel):
    # Feste Anzahl (1–50) oder "auto": Claude gliedert das Video in Themen und
    # erzeugt so viele Clips, wie der Inhalt sinnvoll hergibt (ideal für Podcasts).
    count: int | Literal["auto"] = 5
    min_seconds: float = Field(30.0, gt=0)
    max_seconds: float = Field(60.0, gt=0)
    # Lange Videos werden in Abschnitte dieser Länge (Minuten) zerlegt und einzeln
    # analysiert. Abschnitte überlappen sich, damit kein Clip an der Grenze verloren geht.
    chunk_minutes: float = Field(30.0, ge=5)

    @field_validator("count", mode="before")
    @classmethod
    def _count(cls, v: Any) -> Any:
        if isinstance(v, str):
            v = v.strip().lower()
            if v == "auto":
                return v
            if not v.isdigit():
                raise ValueError(f"clips.count muss eine Zahl oder 'auto' sein, nicht {v!r}")
            v = int(v)
        if isinstance(v, int) and not isinstance(v, bool) and not 1 <= v <= 50:
            raise ValueError("clips.count muss zwischen 1 und 50 liegen (oder 'auto')")
        return v

    @model_validator(mode="after")
    def _check_range(self) -> "ClipConfig":
        if self.min_seconds > self.max_seconds:
            raise ValueError("clips.min_seconds darf nicht größer als clips.max_seconds sein")
        return self

    @property
    def is_auto(self) -> bool:
        return self.count == "auto"


class SubtitleConfig(BaseModel):
    font: str = "Arial"
    fonts_dir: Path | None = None
    font_size: int = 82
    bold: bool = True
    uppercase: bool = False
    text_color: str = "#FFFFFF"
    highlight_color: str = "#FFE400"
    outline_color: str = "#000000"
    outline: float = 6
    shadow: float = 2
    margin_v: int = 480
    margin_h: int = 70
    # Zeilenlänge für die Anzeige im 9:16-Video (große Schrift)
    max_chars_per_line: int = 20
    max_lines: int = 2
    # Neue Untertitel-Seite nach dieser Sprechpause (Sekunden)
    pause_break: float = 0.6
    highlight_scale: int = 110

    @field_validator("text_color", "highlight_color", "outline_color")
    @classmethod
    def _hex(cls, v: str) -> str:
        return check_hex(v)


class HookTitleConfig(BaseModel):
    """Überschrift (Hook-Titel), die zu Beginn des Clips oben eingeblendet wird.

    Die Standardwerte halten den Text in der Safe Zone von TikTok, Reels und Shorts:
    Oben verdecken die Plattformen ca. 250 px (Tabs, Suche, Kamera-Icon), rechts
    liegen die Aktions-Buttons erst ab etwa der Bildmitte.
    """

    enabled: bool = True
    duration: float = Field(5.0, gt=0)  # Sekunden ab Clipbeginn
    font: str | None = None  # None = Schrift der Untertitel
    font_size: int = 70
    bold: bool = True
    uppercase: bool = False
    text_color: str = "#000000"
    # box=True: Text auf farbiger Fläche (box_color); sonst Outline in box_color
    box: bool = True
    box_color: str = "#FFFFFF"
    box_padding: float = 16
    margin_v: int = 290  # Abstand vom oberen Rand (px bei 1920 Höhe)
    margin_h: int = 90
    max_chars_per_line: int = 22
    max_lines: int = 3
    fade_in: float = 0.15
    fade_out: float = 0.3

    @field_validator("text_color", "box_color")
    @classmethod
    def _hex(cls, v: str) -> str:
        return check_hex(v)


class TranslationConfig(BaseModel):
    max_chars_per_line: int = 42
    max_lines: int = 2


class CropConfig(BaseModel):
    face_tracking: bool = True
    face_model: str = "full"  # "full" (auch kleine Gesichter) oder "short" (Nahaufnahmen)
    # Aktiven Sprecher über Lippenbewegung erkennen (sonst: größtes Gesicht)
    active_speaker: bool = True
    # Sprecherwechsel über die Stimme erkennen (Stimmabdrücke, ONNX-Modell ~26 MB); die
    # Lippen entscheiden dann nur noch, welches Gesicht zu welcher Stimme gehört
    voice_diarization: bool = True
    # Lippenbewegung braucht eine feinere Abtastung als reines Gesichtstracking
    sample_fps: float = 8.0
    # Neuer Sprecher muss so lange klar dominieren, bevor geschnitten wird
    speaker_switch_seconds: float = 0.8
    # Mindestdauer einer Einstellung nach einem Schnitt
    min_shot_seconds: float = 1.5
    # Kamera bewegt sich erst, wenn das Gesicht so weit (Anteil der Bildbreite) abweicht
    deadzone: float = 0.08
    min_detection_confidence: float = 0.5


class ExportConfig(BaseModel):
    width: int = 1080
    height: int = 1920
    fps: int = 30
    crf: int = 20
    preset: str = "medium"
    audio_bitrate: str = "160k"
    loudnorm: bool = True


class Settings(BaseModel):
    download: DownloadConfig = DownloadConfig()
    whisper: WhisperConfig = WhisperConfig()
    llm: LLMConfig = LLMConfig()
    clips: ClipConfig = ClipConfig()
    subtitles: SubtitleConfig = SubtitleConfig()
    hook_title: HookTitleConfig = HookTitleConfig()
    translation: TranslationConfig = TranslationConfig()
    crop: CropConfig = CropConfig()
    export: ExportConfig = ExportConfig()
    target_language: str = "de"
    cache_dir: Path = Path(".cache/ytclips")

    @property
    def anthropic_api_key(self) -> str | None:
        return os.environ.get("ANTHROPIC_API_KEY") or None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merged `override` in `base`; None-Werte (nicht gesetzte CLI-Optionen) werden ignoriert."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict):
            out[key] = _deep_merge(out[key] if isinstance(out.get(key), dict) else {}, value)
        elif value is not None:
            out[key] = value
    return out


def load_settings(config_path: Path | None = None, overrides: dict[str, Any] | None = None) -> Settings:
    """Lädt .env, optional config.yaml und wendet CLI-Overrides an."""
    load_dotenv()

    data: dict[str, Any] = {}
    path = config_path
    if path is None:
        path = next((Path(p) for p in DEFAULT_CONFIG_FILES if Path(p).is_file()), None)
    elif not path.is_file():
        raise YtclipsError(f"Konfigurationsdatei nicht gefunden: {path}")

    if path is not None:
        log.debug("Lade Konfiguration aus %s", path)
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise YtclipsError(f"{path} ist kein gültiges YAML: {exc}") from exc
        if not isinstance(loaded, dict):
            raise YtclipsError(f"{path} muss ein YAML-Mapping enthalten.")
        data = loaded

    if overrides:
        data = _deep_merge(data, overrides)

    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        raise YtclipsError(f"Ungültige Konfiguration:\n{exc}") from exc
