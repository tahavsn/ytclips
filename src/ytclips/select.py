"""Schritt 4: Die stärksten Abschnitte für Shorts auswählen.

Claude bekommt das Transkript mit nummerierten Segmenten und antwortet mit
Segment-ids. Weil Segmente an Satzgrenzen enden (siehe transcribe.resegment),
liegen die Schnittpunkte automatisch auf Satzgrenzen. `parse_selection`
validiert die Antwort und korrigiert Länge, Überlappungen und Grenzen.

Zwei Modi:
- feste Anzahl (`--clips 5`): die N stärksten Clips, nach score sortiert;
- Auto-Modus (`--clips auto`): Claude gliedert das Video in Themen und wählt pro
  ergiebigem Thema einen (oder wenige) Clips – die Anzahl ergibt sich aus dem Inhalt.

Lange Videos (Podcasts) werden in überlappende Abschnitte zerlegt (`split_chunks`),
damit jede Anfrage überschaubar bleibt und das Modell den Überblick behält.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from . import llm
from .config import ClipConfig, Settings
from .errors import SelectionError
from .models import ClipCandidate, Segment, Transcript
from .transcribe import ends_sentence

log = logging.getLogger(__name__)

# Puffer an den Schnittkanten, damit kein Wort angeschnitten wird
LEAD_IN = 0.15
TAIL_OUT = 0.35

# Bei Änderungen an den Prompts erhöhen – macht gecachte Auswahlen ungültig.
PROMPT_VERSION = 2

# Heuristik im Auto-Modus: ungefähr ein Clip pro so vielen Sekunden Video
HEURISTIC_AUTO_SECONDS_PER_CLIP = 300


class ClipSuggestion(BaseModel):
    start_id: int
    end_id: int
    title: str
    hook: str
    reason: str
    score: float
    topic: str = ""


class SelectionResponse(BaseModel):
    clips: list[ClipSuggestion]


SYSTEM = """Du bist ein erfahrener Social-Media-Editor und schneidest virale Short-Form-Clips
(YouTube Shorts, Instagram Reels, TikTok) aus langen Videos.

Ein guter Clip:
- hat einen starken Hook in den ersten 1–3 Sekunden (überraschende Aussage, Frage, Konflikt, Zahl),
- ist in sich abgeschlossen und ohne den Rest des Videos verständlich,
- endet mit einer Pointe, Erkenntnis oder einem klaren Abschluss – nicht mitten im Gedanken,
- enthält keine Begrüßungen, Sponsor-Hinweise oder "Abonniert den Kanal"-Passagen.

Du antwortest ausschließlich mit Segment-ids aus dem Transkript. start_id ist das erste,
end_id das letzte Segment des Clips (inklusive). Clips dürfen sich nicht überschneiden.

Felder:
- title: Die Überschrift, die in den ersten Sekunden groß oben im Video eingeblendet wird.
  Kurz, emotional und neugierig machend (ideal 25–45, höchstens 55 Zeichen ohne Emojis), passt
  zum Inhalt des Clips. Ende mit "?", wenn der Titel eine Frage ist, sonst mit "!" (bei
  überraschenden Fragen auch "?!"). Danach 1–2 passende Emojis, die die Stimmung treffen
  (z. B. 🤯 😳 😂 🔥 🤖 💸 👀) – nicht beliebig, nicht mehr als zwei. Keine Hashtags, keine
  Anführungszeichen. Beispiele: "Ist Vibe Coding echtes Programmieren? 🤔", "Die KI hat mich
  komplett angelogen! 😳". Sprache: siehe Anfrage.
- hook: der Einstieg bzw. die Kernaussage des Clips in einem Satz (Sprache wie title).
- reason: kurze Begründung der Auswahl auf Deutsch.
- topic: das Thema des Abschnitts in wenigen Wörtern auf Deutsch.
- score: deine Einschätzung des viralen Potenzials von 0 bis 100."""


def format_transcript(transcript: Transcript, first: int = 0, last: int | None = None) -> str:
    """Transkript als nummerierte Zeilen; die ids sind global (auch in Abschnitten)."""
    segments = transcript.segments
    last = len(segments) - 1 if last is None else last
    return "\n".join(
        f"[{i}] {segments[i].start:7.1f}-{segments[i].end:7.1f} | {segments[i].text}"
        for i in range(first, last + 1)
    )


def _language_name(code: str) -> str:
    from .translate import LANGUAGE_NAMES

    return LANGUAGE_NAMES.get(code.split("-")[0].lower(), code)


def build_prompt(
    transcript: Transcript,
    cfg: ClipConfig,
    n: int | None,
    *,
    title_language: str = "de",
    chunk: tuple[int, int] | None = None,
    chunk_index: int = 0,
    chunk_total: int = 1,
    known_topics: list[str] | None = None,
) -> str:
    """Baut die Anfrage. n=None bedeutet Auto-Modus (Anzahl ergibt sich aus den Themen)."""
    first, last = chunk if chunk is not None else (0, len(transcript.segments) - 1)
    length = (
        f"Jeder Clip muss zwischen {cfg.min_seconds:.0f} und {cfg.max_seconds:.0f} Sekunden lang sein "
        f"(Ende des letzten minus Start des ersten Segments)."
    )
    if n is None:
        task = (
            "Gehe das Video chronologisch durch und gliedere es in seine Themen. Für jedes Thema, "
            "das einen eigenständigen, starken Clip hergibt, wählst du den besten Abschnitt; bei langen, "
            "ergiebigen Themen auch zwei oder drei, aber nur, wenn sie unterschiedliche Aussagen haben. "
            "Themen ohne starken Moment (Smalltalk, Organisatorisches, Werbung, Wiederholungen) lässt du "
            "weg. Die Anzahl der Clips ergibt sich allein aus dem Inhalt – lieber ein Clip weniger als "
            "ein schwacher, aber auch keinen guten Moment auslassen. Gib bei jedem Clip das Thema an. "
            f"{length} Sortiere chronologisch."
        )
    else:
        task = (
            f"Wähle die {n} stärksten Abschnitte für Shorts aus, möglichst aus unterschiedlichen Themen. "
            f"{length} Sortiere nach score absteigend."
        )

    parts = [
        task,
        "",
        f"Sprache des Transkripts: {transcript.language}",
        f"Sprache für title und hook: {_language_name(title_language)}",
        f"Videolänge: {transcript.duration:.0f} s",
    ]
    if chunk_total > 1:
        seg = transcript.segments
        parts.append(
            f"Dies ist Abschnitt {chunk_index + 1} von {chunk_total} "
            f"({seg[first].start:.0f}–{seg[last].end:.0f} s). Wähle nur Clips aus diesem Abschnitt."
        )
    if known_topics:
        parts.append(
            "Bereits aus früheren Abschnitten gewählte Themen (keinen Clip mit derselben Aussage "
            "wiederholen): " + "; ".join(known_topics)
        )
    parts += ["", f"Transkript (Format: [id] start-ende | Text):\n{format_transcript(transcript, first, last)}"]
    return "\n".join(parts)


def split_chunks(transcript: Transcript, cfg: ClipConfig) -> list[tuple[int, int]]:
    """Teilt lange Transkripte in überlappende Abschnitte (Segment-id-Bereiche, inklusive).

    Die Überlappung ist länger als ein Clip, damit jeder mögliche Clip vollständig in
    mindestens einem Abschnitt liegt. Ein sehr kurzer Rest wird an den letzten Abschnitt angehängt.
    """
    segments = transcript.segments
    if not segments:
        return []
    size = cfg.chunk_minutes * 60
    overlap = cfg.max_seconds + 30
    total = segments[-1].end
    if total - segments[0].start <= size * 1.25:
        return [(0, len(segments) - 1)]

    chunks: list[tuple[int, int]] = []
    first = 0
    while True:
        limit = segments[first].start + size
        if total - limit <= size * 0.25:
            chunks.append((first, len(segments) - 1))
            break
        last = first
        while last + 1 < len(segments) and segments[last + 1].end <= limit:
            last += 1
        chunks.append((first, last))
        # Nächster Abschnitt beginnt `overlap` Sekunden vor dem Ende, auf einem Satzanfang
        nxt = last
        while nxt > first + 1 and segments[last].end - segments[nxt].start < overlap:
            nxt -= 1
        while nxt > first + 1 and not _ends_sentence(segments[nxt - 1]):
            nxt -= 1
        first = max(nxt, first + 1)
    return chunks


def select_clips(
    transcript: Transcript, settings: Settings, client=None, *, title_language: str | None = None
) -> list[ClipCandidate]:
    cfg = settings.clips
    title_language = title_language or settings.target_language
    # Bei fester Anzahl etwas mehr anfragen, damit nach der Validierung genug übrig bleiben
    requested = None if cfg.is_auto else cfg.count + max(1, math.ceil(cfg.count * 0.5))
    chunks = split_chunks(transcript, cfg)
    client = client or llm.make_client(settings)
    if cfg.is_auto:
        log.info("Lasse Claude das Video nach Themen gliedern und passende Clips wählen …")
    else:
        log.info("Lasse Claude die %d besten Clips auswählen …", cfg.count)
    if len(chunks) > 1:
        log.info("Langes Video: Analyse in %d Abschnitten à ca. %.0f min.", len(chunks), cfg.chunk_minutes)

    suggestions: list[ClipSuggestion] = []
    for idx, chunk in enumerate(chunks):
        if len(chunks) > 1:
            log.info("  Abschnitt %d/%d …", idx + 1, len(chunks))
        topics = list(dict.fromkeys(s.topic for s in suggestions if s.topic)) if cfg.is_auto else None
        response = llm.structured(
            client,
            model=settings.llm.model,
            system=SYSTEM,
            prompt=build_prompt(
                transcript, cfg, requested,
                title_language=title_language, chunk=chunk, chunk_index=idx,
                chunk_total=len(chunks), known_topics=topics,
            ),
            schema=SelectionResponse,
            effort=settings.llm.select_effort,
        )
        # Ids außerhalb des Abschnitts verwerfen (das Modell soll nur hier auswählen)
        first, last = chunk
        suggestions += [c for c in response.clips if first <= c.start_id <= last and first <= c.end_id <= last]
    return parse_selection(SelectionResponse(clips=suggestions), transcript, cfg)


def heuristic_auto_count(transcript: Transcript) -> int:
    """Grobe Clip-Anzahl für die Heuristik im Auto-Modus (sie kennt keine Themen)."""
    return max(1, round(transcript.duration / HEURISTIC_AUTO_SECONDS_PER_CLIP))


# --------------------------------------------------------------------------- Parsing


def _coerce(raw: SelectionResponse | dict[str, Any] | list | str) -> list[ClipSuggestion]:
    """Akzeptiert das Pydantic-Objekt, ein dict/list oder einen JSON-String (ggf. mit ```-Fences)."""
    if isinstance(raw, SelectionResponse):
        return raw.clips
    if isinstance(raw, str):
        text = raw.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if fence:
            text = fence.group(1).strip()
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SelectionError(f"Antwort ist kein gültiges JSON: {exc}") from exc
    if isinstance(raw, list):
        raw = {"clips": raw}
    try:
        return SelectionResponse.model_validate(raw).clips
    except ValidationError as exc:
        raise SelectionError(f"Antwort passt nicht zum erwarteten Schema: {exc}") from exc


def _ends_sentence(seg: Segment) -> bool:
    return ends_sentence(seg.text)


def _span(segments: list[Segment], s: int, e: int) -> float:
    return segments[e].end - segments[s].start


def align_clip(segments: list[Segment], start: int, end: int, cfg: ClipConfig) -> tuple[int, int] | None:
    """Passt (start, end) an Satzgrenzen und an die erlaubte Länge an.

    Gibt None zurück, wenn sich kein gültiger Clip bilden lässt.
    """
    n = len(segments)
    if n == 0:
        return None
    start, end = max(0, min(start, n - 1)), max(0, min(end, n - 1))
    if start > end:
        start, end = end, start

    # Start auf Satzanfang ziehen: vorheriges Segment muss einen Satz beenden.
    for _ in range(3):
        if start == 0 or _ends_sentence(segments[start - 1]):
            break
        if _span(segments, start - 1, end) > cfg.max_seconds:
            break
        start -= 1

    # Ende auf Satzende schieben.
    for _ in range(4):
        if _ends_sentence(segments[end]) or end == n - 1:
            break
        if _span(segments, start, end + 1) > cfg.max_seconds:
            break
        end += 1

    # Zu kurz: nach hinten (bevorzugt bis Satzende), dann nach vorne erweitern.
    while _span(segments, start, end) < cfg.min_seconds:
        if end < n - 1 and _span(segments, start, end + 1) <= cfg.max_seconds:
            end += 1
        elif start > 0 and _span(segments, start - 1, end) <= cfg.max_seconds:
            start -= 1
        else:
            break
    while (
        end < n - 1
        and not _ends_sentence(segments[end])
        and _span(segments, start, end + 1) <= cfg.max_seconds
    ):
        end += 1

    # Zu lang: von hinten kürzen, bevorzugt auf ein Satzende.
    if _span(segments, start, end) > cfg.max_seconds:
        fitting = [e for e in range(start, end + 1) if _span(segments, start, e) <= cfg.max_seconds]
        if not fitting:
            return None
        sentence_ends = [e for e in fitting if _ends_sentence(segments[e]) and _span(segments, start, e) >= cfg.min_seconds]
        end = sentence_ends[-1] if sentence_ends else fitting[-1]

    duration = _span(segments, start, end)
    # Kleine Toleranz nach unten, z. B. wenn das Video selbst kürzer ist
    if duration < cfg.min_seconds * 0.8 or duration > cfg.max_seconds + 1e-6:
        return None
    return start, end


def _overlap(a: ClipCandidate, b: ClipCandidate) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    return max(0.0, inter) / max(1e-6, min(a.duration, b.duration))


def parse_selection(
    raw: SelectionResponse | dict[str, Any] | list | str,
    transcript: Transcript,
    cfg: ClipConfig,
    max_overlap: float = 0.2,
) -> list[ClipCandidate]:
    """Validiert die Modellantwort und erzeugt die Clips.

    Feste Anzahl: bis zu cfg.count Clips, nach score sortiert.
    Auto-Modus: alle gültigen, nicht überlappenden Clips, chronologisch sortiert.
    Bei Überlappungen gewinnt immer der Clip mit dem höheren score.
    """
    suggestions = _coerce(raw)
    segments = transcript.segments
    if not segments:
        raise SelectionError("Transkript ist leer.")

    candidates: list[ClipCandidate] = []
    for sug in sorted(suggestions, key=lambda s: s.score, reverse=True):
        if not (0 <= sug.start_id < len(segments)) or not (0 <= sug.end_id < len(segments)):
            log.warning("Verwerfe Clip '%s': Segment-id außerhalb des Transkripts.", sug.title)
            continue
        aligned = align_clip(segments, sug.start_id, sug.end_id, cfg)
        if aligned is None:
            log.warning("Verwerfe Clip '%s': Länge lässt sich nicht auf %g–%g s bringen.",
                        sug.title, cfg.min_seconds, cfg.max_seconds)
            continue
        s, e = aligned
        prev_end = segments[s - 1].end if s > 0 else 0.0
        next_start = segments[e + 1].start if e + 1 < len(segments) else transcript.duration
        clip = ClipCandidate(
            start=round(max(prev_end, segments[s].start - LEAD_IN, 0.0), 3),
            end=round(min(next_start, segments[e].end + TAIL_OUT, transcript.duration or segments[e].end + TAIL_OUT), 3),
            title=sug.title.strip()[:80] or f"Clip {len(candidates) + 1}",
            hook=sug.hook.strip(),
            reason=sug.reason.strip(),
            score=max(0.0, min(100.0, float(sug.score))),
            topic=sug.topic.strip(),
        )
        if any(_overlap(clip, c) > max_overlap for c in candidates):
            log.info("Verwerfe Clip '%s': überschneidet sich mit einem besseren Clip.", clip.title)
            continue
        candidates.append(clip)
        if not cfg.is_auto and len(candidates) >= cfg.count:
            break

    if not candidates:
        raise SelectionError(
            "Es konnte kein gültiger Clip ausgewählt werden.",
            hint="Ist das Video lang genug? Passe ggf. --min-len/--max-len an.",
        )
    if cfg.is_auto:
        candidates.sort(key=lambda c: c.start)
        log.info("Auto-Modus: %d Clips gefunden.", len(candidates))
    elif len(candidates) < cfg.count:
        log.warning("Nur %d von %d gewünschten Clips gefunden.", len(candidates), cfg.count)
    return candidates


# --------------------------------------------------------------------------- Heuristik

_HOOK_PATTERN = re.compile(
    r"\?|!|\b(you|du|ihr|why|warum|how|wie|secret|geheim|never|nie|always|immer|mistake|fehler)\b|\d",
    re.IGNORECASE,
)


def _shorten(text: str, max_len: int) -> str:
    """Kürzt an einer Wortgrenze und hängt "…" an (für Titel aus der Heuristik)."""
    text = text.strip()
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 1].rsplit(" ", 1)[0].rstrip(",;:-–")
    return (cut or text[: max_len - 1]) + "…"


def heuristic_selection(transcript: Transcript, cfg: ClipConfig) -> SelectionResponse:
    """Offline-Fallback ohne API: bewertet Fenster nach Hook-Signalen und Sprechdichte."""
    segments = transcript.segments
    windows: list[ClipSuggestion] = []
    for s in range(len(segments)):
        if s > 0 and not _ends_sentence(segments[s - 1]):
            continue
        e = s
        while e + 1 < len(segments) and _span(segments, s, e + 1) <= cfg.max_seconds:
            e += 1
            if _span(segments, s, e) >= cfg.min_seconds and _ends_sentence(segments[e]):
                break
        if _span(segments, s, e) < cfg.min_seconds:
            continue
        hook = segments[s].text
        words = sum(len(seg.words) or len(seg.text.split()) for seg in segments[s : e + 1])
        density = words / max(1.0, _span(segments, s, e))
        score = 40 * min(1.0, density / 3.0) + 15 * len(_HOOK_PATTERN.findall(hook))
        windows.append(
            ClipSuggestion(
                start_id=s,
                end_id=e,
                title=_shorten(hook, 55),
                hook=hook,
                reason=f"Heuristik: {density:.1f} Wörter/s, Hook-Signale im ersten Satz.",
                score=round(min(100.0, score), 1),
            )
        )
    return SelectionResponse(clips=windows)
