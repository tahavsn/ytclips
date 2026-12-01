"""Schritt 5: 9:16-Crop – mit MediaPipe-Gesichtstracking oder als Center-Crop.

Ablauf beim Tracking:
1. Frames des Clips mit `sample_fps` abtasten und Gesichter erkennen (MediaPipe,
   Full-Range-Modell). Breite Frames werden zusätzlich in überlappenden Kacheln
   analysiert, damit auch kleine Gesichter in Totalen (Podcast-Runden) gefunden werden.
2. Aktiver Sprecher: Für jedes Gesicht misst der FaceLandmarker die Mundöffnung.
   Gesichter werden über die Zeit zu Tracks verbunden; wer während gesprochener
   Wörter (Transkript) die Lippen am stärksten bewegt, ist der Sprecher. Gewechselt
   wird erst, wenn ein anderer Track eine Weile klar dominiert (Hysterese) – dann
   als harter Schnitt, wie bei einer echten Bildregie.
   Ohne Landmarker-Modell gilt das größte Gesicht (mit Bonus für Kontinuität).
3. Glätten (Median) und "Deadzone-Kamera": innerhalb einer Einstellung bewegt sich
   die Kamera erst, wenn der Sprecher deutlich und anhaltend aus der Mitte wandert.
4. Keyframes -> stückweise lineare ffmpeg-Expression für den crop-Filter.
"""

from __future__ import annotations

import contextlib
import logging
import os
import statistics
import sys
import urllib.request
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .config import CropConfig

log = logging.getLogger(__name__)

# "full" erkennt auch kleine Gesichter in Totalen (Podcasts, Bühnen), "short" ist für Selfie-Nähe.
MODEL_URLS = {
    "full": "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_full_range/float16/latest/blaze_face_full_range.tflite",
    "short": "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
}
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
TILE_SIZE = 0.6  # Kachelgröße für die Erkennung (Anteil der Bildhöhe)
# Kacheln sind teuer (≈12 Erkennungen statt 1) – nur jedes n-te Sample als Sicherheitsnetz
TILE_EVERY = 4
LANDMARK_MARGIN = 2.2  # Ausschnitt um ein Gesicht für den Landmarker (x Gesichtsgröße)
LANDMARK_INPUT = 192  # Gesichtsausschnitte werden auf diese Kantenlänge skaliert
# Unterhalb dieser Lippenbewegung spricht niemand sichtbar (Rauschen der Landmarks)
MIN_ACTIVITY = 0.008
# Deutliches Sprechen – nötig, um einen Sprecher abzulösen, dessen Lippen nicht messbar sind
STRONG_ACTIVITY = 0.010
# Ruhe-Mundöffnung wird um diesen Wert ergänzt, bevor sie die Lippenbewegung teilt (siehe
# `speech_scores`) – verhindert, dass winzige Öffnungen (Profil, Rauschen) explodieren
MOUTH_BASE = 0.04
TRANSITION = 0.35  # Sekunden für einen Kameraschwenk
# So lange darf der Detektor den aktuellen Sprecher verlieren (ohne Kameraschnitt), bevor
# ein anderer übernimmt – Gesichter im Profil werden oft nur in jedem zweiten Frame gefunden
LOST_SECONDS = 2.0
CUT_THRESHOLD = 0.25  # Sprung > 25 % der Bildbreite = Szenenwechsel -> harter Schnitt
# Pause zwischen zwei Wörtern, ab der eine neue Äußerung beginnt (möglicher Sprecherwechsel)
PHRASE_PAUSE = 0.3
# So weit darf ein Sprecherschnitt auf den Beginn der Äußerung vorverlegt werden. Die
# Lippenmessung erkennt den neuen Sprecher erst verzögert (Messfenster, Hysterese, Profil-
# ansicht beim Zuwenden) – ohne Vorverlegung sieht man die ersten Worte beim Falschen.
MAX_BACKDATE = 2.5
ACTIVITY_WINDOW = 0.6  # Lippenbewegung wird über ±so viele Sekunden gemittelt
# Stimme -> Gesicht (siehe `map_voices`): Anteil der Lippen-Führung, ab dem ein Gesicht als
# Sprecher einer Stimme gilt
MIN_LEAD_SHARE = 0.5
OWN_VOICE_RATIO = 0.5
# Typische relative Lippenbewegung beim Sprechen liegt bei 0,2–0,8; darunter wird nur
# gelächelt, genickt oder mitgemurmelt
MIN_SPEAKING = 0.18
VOICE_HOLD = 4.0  # so lange bleibt die Kamera beim Gesicht der Stimme, wenn es verschwindet
# Gesicht gilt als "nicht messbar", wenn höchstens dieser Anteil seiner Samples Lippen hat
MAX_HIDDEN_MEASURED = 0.3


@dataclass
class CropPlan:
    src_w: int
    src_h: int
    crop_w: int
    crop_h: int
    y: int
    keyframes: list[tuple[float, float]] = field(default_factory=list)  # (t, x links)
    mode: str = "center"

    def x_expr(self) -> str:
        """ffmpeg-Expression für x in Abhängigkeit von t (stückweise linear)."""
        if not self.keyframes:
            return str((self.src_w - self.crop_w) // 2)
        kf = self.keyframes
        expr = f"{kf[-1][1]:.1f}"
        for (t0, x0), (t1, x1) in reversed(list(zip(kf, kf[1:]))):
            if abs(x1 - x0) < 0.5 or t1 - t0 < 1e-3:
                seg = f"{x0:.1f}"
            else:
                seg = f"{x0:.1f}+({x1 - x0:.1f})*(t-{t0:.3f})/{t1 - t0:.3f}"
            expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
        return expr

    def filter(self) -> str:
        return f"crop={self.crop_w}:{self.crop_h}:'{self.x_expr()}':{self.y}"


def crop_size(width: int, height: int, aspect: float = 9 / 16) -> tuple[int, int]:
    """Größtmöglicher Ausschnitt mit Seitenverhältnis `aspect` (gerade Pixelzahlen)."""
    crop_w = int(height * aspect) // 2 * 2
    crop_h = height // 2 * 2
    if crop_w > width:
        crop_w = width // 2 * 2
        crop_h = int(width / aspect) // 2 * 2
    return crop_w, crop_h


def center_plan(width: int, height: int) -> CropPlan:
    cw, ch = crop_size(width, height)
    return CropPlan(width, height, cw, ch, (height - ch) // 2, [], "center")


# --------------------------------------------------------------------------- Glättung


def fill_gaps(samples: list[tuple[float, float | None]]) -> list[tuple[float, float]] | None:
    """Ersetzt fehlende Erkennungen durch den letzten (bzw. nächsten) bekannten Wert."""
    known = [x for _, x in samples if x is not None]
    if not known:
        return None
    out: list[tuple[float, float]] = []
    last = known[0]
    for t, x in samples:
        if x is not None:
            last = x
        out.append((t, last))
    return out


def median_filter(values: list[float], window: int = 5) -> list[float]:
    half = window // 2
    return [statistics.median(values[max(0, i - half) : i + half + 1]) for i in range(len(values))]


def smooth_track(
    samples: list[tuple[float, float | None]],
    frame_w: int,
    crop_w: int,
    deadzone: float = 0.08,
    min_hits: int = 2,
    cuts: set[float] | None = None,
) -> list[tuple[float, float]]:
    """Wandelt rohe Gesichts-x-Mitten in ruhige Kamera-Keyframes (t, x_links).

    `cuts`: Zeitpunkte (Sample-Zeiten) mit Sprecherwechsel – dort springt die Kamera
    sofort per hartem Schnitt, unabhängig von Deadzone und Mindesttreffern.
    """
    cuts = cuts or set()
    filled = fill_gaps(samples)
    if not filled:
        return []
    times = [t for t, _ in filled]
    centers = median_filter([x for _, x in filled])
    max_x = frame_w - crop_w

    def left(cx: float) -> float:
        return float(min(max(cx - crop_w / 2, 0), max_x))

    threshold = deadzone * frame_w
    cam = centers[0]
    keyframes = [(times[0], left(cam))]
    hits = 0
    first_hit_t = times[0]
    for t, cx in zip(times, centers):
        # Sprecherwechsel: harter Schnitt – aber nur, wenn sich das Bild wirklich ändert
        # (derselbe Mensch mit neuer Track-id soll keinen Mini-Sprung auslösen)
        if t in cuts and abs(cx - cam) > threshold:
            keyframes.append((t, left(cam)))
            cam = cx
            keyframes.append((t + 0.001, left(cam)))
            hits = 0
            continue
        if abs(cx - cam) > threshold:
            if hits == 0:
                first_hit_t = t
            hits += 1
            if hits >= min_hits:
                # Bewegung ab dem ersten Treffer; große Sprünge (Szenenwechsel) als harter Schnitt
                is_cut = abs(cx - cam) > CUT_THRESHOLD * frame_w
                keyframes.append((first_hit_t, left(cam)))
                cam = cx
                keyframes.append((first_hit_t + (0.001 if is_cut else TRANSITION), left(cam)))
                hits = 0
        else:
            hits = 0
    # Doppelte/rückwärts laufende Zeiten bereinigen
    cleaned: list[tuple[float, float]] = []
    for t, x in keyframes:
        if cleaned and t <= cleaned[-1][0]:
            cleaned[-1] = (cleaned[-1][0], x)
        else:
            cleaned.append((round(t, 3), round(x, 1)))
    return cleaned


# --------------------------------------------------------------------------- Sprechererkennung


@dataclass
class FaceObs:
    """Ein erkanntes Gesicht in einem Sample (Pixel im Originalframe)."""

    cx: float
    cy: float
    size: float  # Kantenlänge der Bounding-Box (max. aus Breite/Höhe)
    mouth: float | None = None  # Mundöffnung relativ zum Augenabstand (None = keine Landmarks)
    track: int = -1


Frames = list[tuple[float, list[FaceObs]]]  # (t relativ zum Clipstart, Gesichter)


def merge_detections(faces: list[FaceObs]) -> list[FaceObs]:
    """Entfernt Duplikate aus überlappenden Kacheln (größere Box gewinnt)."""
    kept: list[FaceObs] = []
    for f in sorted(faces, key=lambda f: f.size, reverse=True):
        if all(abs(f.cx - k.cx) > 0.5 * k.size or abs(f.cy - k.cy) > 0.5 * k.size for k in kept):
            kept.append(f)
    return kept


def assign_tracks(frames: Frames, max_gap: float = 1.5) -> int:
    """Verbindet Gesichter über die Zeit zu Tracks (nächster Nachbar). Gibt die Anzahl zurück.

    Ein Gesicht gehört zu einem Track, wenn es weniger als eine Gesichtsgröße von dessen
    letzter Position entfernt ist. Nach einem Kameraschnitt entstehen neue Tracks.
    """
    tracks: dict[int, tuple[float, FaceObs]] = {}  # id -> (zuletzt gesehen, Beobachtung)
    next_id = 0
    for t, faces in frames:
        free = {tid: v for tid, v in tracks.items() if t - v[0] <= max_gap}
        pairs = sorted(
            (abs(f.cx - o.cx) + abs(f.cy - o.cy), i, tid)
            for i, f in enumerate(faces)
            for tid, (_, o) in free.items()
            if abs(f.cx - o.cx) + abs(f.cy - o.cy) < max(f.size, o.size)
        )
        used_faces: set[int] = set()
        for _, i, tid in pairs:
            if i in used_faces or tid not in free:
                continue
            faces[i].track = tid
            used_faces.add(i)
            del free[tid]
        for i, f in enumerate(faces):
            if i not in used_faces:
                f.track = next_id
                next_id += 1
            tracks[f.track] = (t, f)
    return next_id


def stitch_tracks(frames: Frames, max_gap: float = 1.5, max_overlap: float = 0.5) -> int:
    """Verbindet Track-Bruchstücke derselben Person. Gibt die Anzahl der Verbindungen zurück.

    Lehnt sich jemand vor oder liefert der Detektor kurz eine zweite Box (Kachel + Vollbild),
    reißt der Track ab und die Person läuft unter neuer id weiter – samt verlorener
    Lippen-Historie. Beginnt ein Track kurz nach dem Ende (oder höchstens `max_overlap`
    Sekunden vor dem Ende) eines anderen an fast derselben Stelle, ist es dieselbe Person.
    In Überlappungs-Samples bleibt nur die Beobachtung des neuen Tracks.
    """
    span: dict[int, list] = {}  # id -> [erste t, letzte t, erste Obs, letzte Obs]
    for t, faces in frames:
        for f in faces:
            if f.track not in span:
                span[f.track] = [t, t, f, f]
            span[f.track][1], span[f.track][3] = t, f
    rename: dict[int, int] = {}
    continued: set[int] = set()
    for tid in sorted(span, key=lambda k: span[k][0]):
        first_t, _, first, _ = span[tid]
        best = None
        for oid, (o_first, o_last, _, last) in span.items():
            if oid == tid or oid in continued or o_first >= first_t:
                continue
            if not (first_t - max_gap <= o_last <= first_t + max_overlap):
                continue
            dist = abs(first.cx - last.cx) + abs(first.cy - last.cy)
            if dist < max(first.size, last.size) and (best is None or dist < best[0]):
                best = (dist, oid)
        if best is not None:
            continued.add(best[1])
            rename[tid] = best[1]
    if not rename:
        return 0

    def root(tid: int) -> int:
        while tid in rename:
            tid = rename[tid]
        return tid

    for idx, (t, faces) in enumerate(frames):
        by_root: dict[int, FaceObs] = {}
        for f in faces:
            r = root(f.track)
            # Überlappung: die jüngere Beobachtung (neuer Track) gewinnt
            if r not in by_root or span[f.track][0] > span[by_root[r].track][0]:
                by_root[r] = f
        for r, f in by_root.items():
            f.track = r
        frames[idx] = (t, list(by_root.values()))
    return len(rename)


def _despike(pts: list[tuple[float, float]], max_step: float) -> list[tuple[float, float]]:
    """Median über drei aufeinanderfolgende Messungen: entfernt einzelne Ausreißer.

    Dreht jemand den Kopf, liefert der Landmarker für einzelne Frames eine weit offene
    Mundöffnung, obwohl der Mund geschlossen bleibt – jeder Ausreißer erzeugt zwei große
    Änderungen und lässt Zuhörer "sprechen". Echtes Sprechen hält die Öffnung über mehrere
    Messungen und übersteht den Median.
    """
    out = []
    for k, (t, m) in enumerate(pts):
        nb = [pts[j][1] for j in (k - 1, k, k + 1)
              if 0 <= j < len(pts) and abs(pts[j][0] - t) <= max_step]
        out.append((t, statistics.median(nb) if len(nb) == 3 else m))
    return out


def mouth_activity(frames: Frames, window: float = ACTIVITY_WINDOW, max_step: float = 0.35,
                   despike: bool = False) -> list[dict[int, float]]:
    """Lippenbewegung pro Sample und Track: mittlere |Änderung der Mundöffnung| im Fenster ±window.

    Sprechende bewegen die Lippen ständig, Zuhörende kaum – die Änderung ist robuster als
    die Öffnung selbst (manche Menschen haben den Mund in Ruhe leicht offen).
    `despike`: einzelne Ausreißer vorher entfernen (siehe `_despike`).
    """
    series: dict[int, list[tuple[float, float]]] = {}
    for t, faces in frames:
        for f in faces:
            if f.mouth is not None:
                series.setdefault(f.track, []).append((t, f.mouth))
    if despike:
        series = {tid: _despike(pts, max_step) for tid, pts in series.items()}
    # Änderungen zwischen aufeinanderfolgenden Messungen desselben Tracks
    deltas: dict[int, list[tuple[float, float]]] = {
        tid: [((t0 + t1) / 2, abs(m1 - m0)) for (t0, m0), (t1, m1) in zip(pts, pts[1:]) if t1 - t0 <= max_step]
        for tid, pts in series.items()
    }
    out: list[dict[int, float]] = []
    for t, faces in frames:
        scores: dict[int, float] = {}
        for f in faces:
            vals = [d for tm, d in deltas.get(f.track, []) if abs(tm - t) <= window]
            if len(vals) >= 2:
                scores[f.track] = sum(vals) / len(vals)
        out.append(scores)
    return out


def speech_scores(frames: Frames, activity: list[dict[int, float]]) -> list[dict[int, float]]:
    """Lippenbewegung relativ zur typischen Mundöffnung des Tracks ("Modulation").

    Lachende oder grinsende Zuhörer haben den Mund weit offen und bewegen ihn dabei
    stark – absolut oft mehr als der eigentliche Sprecher (vor allem, wenn der klein oder
    im Halbprofil zu sehen ist). Sprechen heißt dagegen: Der Mund öffnet und schließt sich
    ständig um eine kleine Ruheöffnung. Teilt man die Bewegung durch die mittlere Öffnung
    des Tracks (Median über den ganzen Clip), liegt der Sprecher zuverlässig vorn. Der
    Median über den ganzen Track ist robuster als ein kurzes Fenster – bei Gesichtern im
    Halbprofil gibt es nur wenige, teils verrauschte Messungen.
    """
    openings: dict[int, list[float]] = {}
    for _, faces in frames:
        for f in faces:
            if f.mouth is not None:
                openings.setdefault(f.track, []).append(f.mouth)
    base = {tid: statistics.median(ms) for tid, ms in openings.items()}
    return [{tid: act / (base.get(tid, 0.0) + MOUTH_BASE) for tid, act in scores.items()} for scores in activity]


def speaker_by_elimination(faces: list[FaceObs], raw: dict[int, float]) -> int | None:
    """Wer spricht, wenn keine messbaren Lippen sich bewegen?

    Im Profil findet der FaceLandmarker keine Lippen – solche Sprecher sind für die
    Lippenmessung unsichtbar. Läuft laut Transkript gerade Sprache, sind aber alle
    messbaren Gesichter still, muss der Sprecher eines der nicht messbaren sein. Gibt es
    genau ein solches (ausreichend großes) Gesicht, ist es der Sprecher.
    """
    if max(raw.values(), default=0.0) >= MIN_ACTIVITY:
        return None
    biggest = max(f.size for f in faces)
    unmeasured = [f for f in faces if f.track not in raw and f.size >= 0.6 * biggest]
    return unmeasured[0].track if len(unmeasured) == 1 else None


def is_speaking(t: float, speech: list[tuple[float, float]], pad: float = 0.25) -> bool:
    return any(s - pad <= t <= e + pad for s, e in speech)


def phrase_starts(words: list[tuple[float, float, str]], pause: float = PHRASE_PAUSE) -> list[float]:
    """Beginn jeder Äußerung: erstes Wort, nach einer Sprechpause oder nach einem Satzende.

    Sprecherwechsel fallen praktisch immer auf solche Grenzen – dorthin wird ein Schnitt
    zurückverlegt (siehe `choose_speaker`).
    """
    starts: list[float] = []
    prev_end: float | None = None
    prev_text = ""
    for start, end, text in words:
        if prev_end is None or start - prev_end >= pause or prev_text.rstrip().endswith((".", "?", "!", "…")):
            starts.append(start)
        prev_end, prev_text = end, text
    return starts


def choose_speaker(
    frames: Frames,
    speech: list[tuple[float, float]] | None = None,
    switch_after: float = 0.8,
    min_shot: float = 1.5,
    dominance: float = 1.5,
    phrases: list[float] | None = None,
    turns: list[tuple[float, float, int]] | None = None,
) -> tuple[list[tuple[float, float | None]], set[float]]:
    """Bestimmt pro Sample die x-Mitte des aktiven Sprechers.

    Gibt (samples, cuts) zurück: samples wie bei `smooth_track`, cuts = Sample-Zeiten,
    an denen auf einen anderen Sprecher geschnitten wird.

    - Ein Track "führt", wenn seine Lippenbewegung während Sprache über `MIN_ACTIVITY` liegt
      und – relativ zur eigenen Mundöffnung (siehe `speech_scores`) – mindestens
      `dominance`-mal so groß ist wie die des Zweitplatzierten. So gewinnt der Sprecher
      auch gegen Zuhörer, die mit offenem Mund lachen. Sind alle messbaren Lippen still,
      obwohl gesprochen wird, führt das einzige nicht messbare Gesicht (Sprecher im Profil,
      siehe `speaker_by_elimination`).
    - Gewechselt wird erst, wenn ein anderer Track `switch_after` Sekunden am Stück führt;
      der Schnitt wird auf den Beginn dieser Phase vorverlegt (die Analyse läuft offline).
    - Vertrauensvorschuss: Ist der aktuelle Sprecher sichtbar, aber nicht messbar (z. B. im
      Profil – dann findet der Landmarker keine Lippen), zählt das nicht als Beleg für einen
      Wechsel. Sonst würde die Kamera genau dann wegspringen, wenn er sich zur Seite dreht.
      Das gilt nur, wenn seine Lippen vorher schon einmal nachweislich geführt haben.
    - Nach einem Schnitt bleibt die Einstellung mindestens `min_shot` Sekunden.
    - Start und Kameraschnitt (aktueller Track verschwindet): Es übernimmt, wer in den
      folgenden Sekunden am häufigsten führt – nicht einfach der erste Treffer, sonst bleibt
      die Kamera an einem kurz lachenden Zuhörer hängen.
    - `turns` (Sprecher-Turns aus der Stimmanalyse, siehe `voice.speaker_turns`): Dann
      entscheidet die Stimme, wann gewechselt wird, und die Lippenbewegung nur, welches
      Gesicht zu welcher Stimme gehört (`map_voices`, `follow_voices`). Die reine
      Lippen-Logik oben bleibt Rückfallebene für Stimmen ohne sichtbares Gesicht.
    - `phrases` (Beginn der Äußerungen, siehe `phrase_starts`): Ein Sprecherschnitt wird auf
      den Beginn der Äußerung vorverlegt, in der der neue Sprecher übernommen hat – höchstens
      `MAX_BACKDATE` Sekunden und nie über einen Moment hinweg, in dem der bisherige
      Sprecher noch nachweislich geführt hat.
    """
    if not frames:
        return [], set()
    activity = mouth_activity(frames)
    steady = mouth_activity(frames, despike=True)
    relative = speech_scores(frames, activity)
    times = [t for t, _ in frames]

    # 1. Führenden Track pro Sample bestimmen (None = unklar / niemand spricht)
    leaders: list[int | None] = []
    # Erste Führung per Lippenmessung (nicht per Ausschlussverfahren) – nur sie begründet
    # den Vertrauensvorschuss in `evidence`
    first_lead: dict[int, float] = {}
    for (t, faces), raw, scores in zip(frames, activity, relative):
        leader = None
        if scores and (speech is None or is_speaking(t, speech)):
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            best_tid, best = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            if raw[best_tid] >= MIN_ACTIVITY and best >= dominance * second:
                leader = best_tid
                first_lead.setdefault(leader, t)
        if leader is None and speech is not None and faces and is_speaking(t, speech):
            leader = speaker_by_elimination(faces, raw)
        leaders.append(leader)

    def visible(i: int) -> dict[int, FaceObs]:
        return {f.track: f for f in frames[i][1]}

    def evidence(j: int, cand: int, cur: int | None) -> bool:
        """Belegt Sample j einen Wechsel von `cur` zu `cand`?"""
        if leaders[j] != cand:
            return False
        # Vertrauensvorschuss nur für jemanden, dessen Lippen schon nachweislich gesprochen
        # haben – nicht für ein Gesicht, das nur mangels Sprecher (Notlösung) oder per
        # Ausschlussverfahren gewählt wurde. Wer dauerhaft im Profil sitzt, könnte sonst nie
        # abgelöst werden, egal wie deutlich ein anderer spricht.
        earned = first_lead.get(cur, float("inf")) <= times[j]
        if not present(j, cur) or cur in activity[j]:
            return True
        if earned:
            return False
        # Gegen einen unmessbaren Sprecher (Ausschlussverfahren) reicht kein Lippenzucken
        # eines Zuhörers (Nicken, Kopfdrehen, "mhm") – nur deutliches, anhaltendes Sprechen
        return steady[j].get(cand, 0.0) >= STRONG_ACTIVITY

    def present(j: int, tid: int | None, slack: float = 0.5) -> bool:
        """Im Bild – oder nur kurz vom Detektor verloren (Profil, Hand vorm Gesicht)?"""
        k = j
        while k >= 0 and times[j] - times[k] <= slack:
            if tid in visible(k):
                return True
            k -= 1
        return False

    def pick(i: int, horizon: float = 3.0) -> int | None:
        """Neue Einstellung: wer in den nächsten Sekunden am häufigsten führt (und jetzt
        sichtbar ist) – nicht einfach der erste Treffer; sonst das größte Gesicht."""
        vis = visible(i)
        votes = Counter(tid for t, tid in zip(times[i:], leaders[i:])
                        if t - times[i] <= horizon and tid in vis)
        if votes:
            return votes.most_common(1)[0][0]
        faces = frames[i][1]
        return max(faces, key=lambda f: f.size).track if faces else None

    first_seen: dict[int, float] = {}
    for t, faces in frames:
        for f in faces:
            first_seen.setdefault(f.track, t)

    # 2. Mit Hysterese einen Track pro Sample festlegen
    current = pick(0)
    chosen: list[int | None] = []
    cuts: set[float] = set()
    shot_start = times[0]
    last_seen = times[0]
    i = 0
    while i < len(frames):
        t = times[i]
        vis = visible(i)
        if current in vis:
            last_seen = t
        elif vis and (t - last_seen > LOST_SECONDS
                      or (t - last_seen > 0.5 and all(first_seen[tid] > last_seen for tid in vis))):
            # Aktueller Sprecher nicht mehr im Bild: Kameraschnitt (alle Gesichter sind neu)
            # oder dauerhaft verschwunden. Setzt der Detektor nur kurz aus, während die
            # anderen weiter im Bild sind, bleibt die Kamera bei ihm.
            current = pick(i)
            shot_start = last_seen = t
        cand = leaders[i]
        if cand is not None and cand != current and t - shot_start >= min_shot and evidence(i, cand, current):
            # Wie lange führt der Kandidat am Stück? Unklare Samples unterbrechen nicht,
            # zählen aber auch nicht als Beleg – mind. 60 % der Samples müssen Belege sein.
            j, run_end, n_total, n_ev, total_at_end = i, t, 0, 0, 1
            while j < len(frames) and leaders[j] in (cand, None):
                n_total += 1
                if evidence(j, cand, current):
                    n_ev += 1
                    run_end, total_at_end = times[j], n_total
                j += 1
            if run_end - t >= switch_after and n_ev >= 0.6 * total_at_end:
                current = cand
                shot_start = last_seen = t
                cuts.add(t)
        chosen.append(current)
        i += 1

    if phrases:
        cuts = _backdate_cuts(times, leaders, chosen, cuts, phrases, min_shot)

    if turns:
        mapping = map_voices(frames, turns, activity, relative)
        if mapping:
            log.debug("Stimmen -> Tracks: %s", mapping)
            chosen, cuts = follow_voices(frames, turns, mapping, chosen)

    # 3. Track -> x-Position (bei kurzzeitig fehlender Erkennung: letzte bekannte)
    samples: list[tuple[float, float | None]] = []
    last_x: dict[int, float] = {}
    for idx, (t, faces) in enumerate(frames):
        for f in faces:
            last_x[f.track] = f.cx
        tid = chosen[idx]
        samples.append((t, last_x.get(tid) if tid is not None else None))
    return samples, cuts


def _backdate_cuts(
    times: list[float],
    leaders: list[int | None],
    chosen: list[int | None],
    cuts: set[float],
    phrases: list[float],
    min_shot: float,
) -> set[float]:
    """Verlegt Sprecherschnitte auf den Beginn der Äußerung des neuen Sprechers (in place
    für `chosen`). Siehe `choose_speaker`."""
    index = {t: i for i, t in enumerate(times)}
    out: set[float] = set()
    prev_cut = times[0]
    for c in sorted(cuts):
        i = index[c]
        new, old = chosen[i], chosen[i - 1] if i > 0 else None
        start = max((p for p in phrases if c - MAX_BACKDATE <= p <= c), default=None)
        j = i
        if start is not None:
            # Führt der Alte noch mitten in dieser Äußerung, gehört ihr Anfang ihm: dann nur
            # bis nach seinem letzten Beleg. (Kurz nach dem Beginn zählt das nicht – die
            # Lippenmessung mittelt über ±ACTIVITY_WINDOW und hinkt nach.)
            old_led = [times[k] for k in range(i) if times[k] >= start + ACTIVITY_WINDOW and leaders[k] == old]
            floor = max(old_led) + 1e-6 if old_led else start - 0.05
            while (j > 0 and times[j - 1] >= floor and times[j - 1] - prev_cut >= min_shot
                   and chosen[j - 1] == old):
                j -= 1
        for k in range(j, i):
            chosen[k] = new
        out.add(times[j])
        prev_cut = times[j]
    return out


# --------------------------------------------------------------------------- Stimme -> Gesicht


def _voice_at(turns: list[tuple[float, float, int]], t: float, pad: float = 0.2) -> int | None:
    for s, e, v in turns:
        if s - pad <= t <= e + pad:
            return v
    return None


def map_voices(
    frames: Frames,
    turns: list[tuple[float, float, int]],
    activity: list[dict[int, float]],
    relative: list[dict[int, float]],
) -> dict[int, list[int]]:
    """Ordnet jeder Stimme (aus `voice.speaker_turns`) die Gesichts-Tracks zu, die sprechen.

    - Lippen-Führung: Ein Track gehört zu einer Stimme, wenn er in mindestens
      `MIN_LEAD_SHARE` der Samples, in denen sie spricht und er messbar ist, die stärkste
      (relative) Lippenbewegung hat. Sprecher liegen hier bei 60–99 %, Zuhörer – auch
      lachende – darunter. Gezählt wird über den ganzen Clip, nicht pro Moment.
    - Wer nur mitredet, weil er ohnehin viel lacht, fällt durch: Die eigene Stimme ist die,
      bei der sich die Lippen eines Tracks am stärksten bewegen; Stimmen, bei denen er
      weniger als `OWN_VOICE_RATIO` davon (oder absolut weniger als `MIN_SPEAKING`) zeigt,
      gehören jemand anderem. Das zählt vor
      allem, wenn der eigentliche Sprecher im Profil sitzt und gar nicht messbar ist.
    - Ein Track darf mehrere Stimmen haben (wer jemanden zitiert, verstellt die Stimme), eine
      Stimme mehrere Tracks, solange diese nie gleichzeitig im Bild sind (Kameraschnitt).
    - Ausschlussverfahren: Hat keine messbare Person die Stimme, gehört sie dem Gesicht, das
      während ihrer Sätze im Bild, aber kaum messbar ist – wer dauerhaft im Profil sitzt.
    """
    voices = sorted({v for *_, v in turns})
    visible: dict[int, dict[int, int]] = {}  # Stimme -> Track -> sichtbare Samples
    measured: dict[int, dict[int, int]] = {}  # Stimme -> Track -> messbare Samples
    leads: dict[int, dict[int, int]] = {}  # Stimme -> Track -> Samples mit Lippen-Führung
    moves: dict[int, dict[int, list[float]]] = {}  # Track -> Stimme -> rel. Lippenbewegung
    span: dict[int, list[float]] = {}  # Track -> [erste, letzte] Zeit
    n_voice: dict[int, int] = {}
    for i, (t, faces) in enumerate(frames):
        for f in faces:
            span.setdefault(f.track, [t, t])[1] = t
        v = _voice_at(turns, t, pad=0.0)
        if v is None:
            continue
        n_voice[v] = n_voice.get(v, 0) + 1
        for f in faces:
            visible.setdefault(v, {}).setdefault(f.track, 0)
            visible[v][f.track] += 1
            if f.track in relative[i]:
                measured.setdefault(v, {}).setdefault(f.track, 0)
                measured[v][f.track] += 1
                moves.setdefault(f.track, {}).setdefault(v, []).append(relative[i][f.track])
        if relative[i]:
            best = max(relative[i], key=relative[i].get)
            if activity[i][best] >= MIN_ACTIVITY:
                leads.setdefault(v, {}).setdefault(best, 0)
                leads[v][best] += 1

    def overlaps(a: int, b: int) -> bool:
        return min(span[a][1], span[b][1]) - max(span[a][0], span[b][0]) > 1.0

    # Typische Lippenbewegung pro Track und Stimme; die eigene Stimme ist die, bei der sich
    # die Lippen am stärksten bewegen
    typical = {k: {v: statistics.median(xs) for v, xs in per.items() if len(xs) >= 8} for k, per in moves.items()}

    def own_voice(k: int, v: int) -> bool:
        level = typical.get(k, {}).get(v, 0.0)
        peak = max(typical.get(k, {}).values(), default=0.0)
        return level >= MIN_SPEAKING and level >= OWN_VOICE_RATIO * peak

    mapping: dict[int, list[int]] = {}
    for v in voices:
        n = n_voice.get(v, 0)
        if not n:
            continue
        cands = []
        for k, m in measured.get(v, {}).items():
            if m >= max(8, 0.25 * visible[v][k]):
                share = leads.get(v, {}).get(k, 0) / m
                if share >= MIN_LEAD_SHARE and own_voice(k, v):
                    cands.append((share, k))
        owners: list[int] = []
        for _, k in sorted(cands, reverse=True):
            if not any(overlaps(k, o) for o in owners):
                owners.append(k)
        if not owners:
            # Ausschlussverfahren auf Stimmebene
            hidden = [k for k, c in visible.get(v, {}).items()
                      if c >= 0.5 * n and measured.get(v, {}).get(k, 0) < MAX_HIDDEN_MEASURED * c]
            if hidden:
                owners = [min(hidden, key=lambda k: measured.get(v, {}).get(k, 0) / visible[v][k])]
        if owners:
            mapping[v] = owners
    return mapping


def follow_voices(
    frames: Frames,
    turns: list[tuple[float, float, int]],
    mapping: dict[int, list[int]],
    fallback: list[int | None],
) -> tuple[list[int | None], set[float]]:
    """Kamera folgt der Stimme: pro Sample der Track des aktiven Sprechers, Schnitte genau
    am Beginn seines Turns. In Pausen bleibt die Einstellung.

    Verschwindet das Gesicht des Sprechers, taucht später aber wieder auf (eingeblendetes
    Bild, Hand vorm Gesicht, Detektor-Aussetzer – auch unter neuer Track-id), bleibt die
    Kamera an seiner letzten Position. Erst wenn es endgültig weg ist (Kameraschnitt) oder die Stimme keinem
    Gesicht zugeordnet ist, entscheidet die Lippenmessung (`fallback`).
    """
    span: dict[int, list[float]] = {}
    for t, faces in frames:
        for f in faces:
            span.setdefault(f.track, [t, t])[1] = t

    def alive(k: int | None, t: float, hold: float = LOST_SECONDS) -> bool:
        return k is not None and k in span and span[k][0] - 0.5 <= t <= span[k][1] + hold

    chosen: list[int | None] = []
    cuts: set[float] = set()
    current: int | None = None
    for i, (t, faces) in enumerate(frames):
        visible = {f.track for f in faces}
        v = _voice_at(turns, t, pad=0.0)
        if v is not None:
            mine = mapping.get(v, [])
            # Die Stimme beweist, dass ihr Sprecher noch da ist – länger halten als ohne Ton
            owners = sorted((k for k in mine if alive(k, t, VOICE_HOLD)), key=lambda k: k not in visible)
            before = [k for k in mine if span[k][1] < t]
            if owners:
                target = owners[0]
            elif before and any(span[k][0] > t for k in mine):
                # Gesicht verdeckt, kommt aber (als neuer Track) wieder: Position halten
                target = max(before, key=lambda k: span[k][1])
            else:
                target = fallback[i]
        else:
            target = current if alive(current, t) else fallback[i]
        if not faces and current is not None:
            target = current  # nichts im Bild (Vollbild-Einblendung): Einstellung halten
        # Wechsel zwischen Bruchstücken derselben Person ist kein Schnitt
        same_person = any(target in ks and current in ks for ks in mapping.values())
        if current is not None and target != current and not same_person:
            cuts.add(t)
        current = target
        chosen.append(current)
    return chosen, cuts


# --------------------------------------------------------------------------- Erkennung


def _download(url: str, path: Path, what: str) -> Path:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Lade %s …", what)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def _model_path(cache_root: Path, variant: str) -> Path:
    if variant not in MODEL_URLS:
        raise ValueError(f"Unbekanntes Gesichtsmodell {variant!r} (erlaubt: {', '.join(MODEL_URLS)})")
    path = cache_root / "models" / f"blaze_face_{variant}_range.tflite"
    return _download(MODEL_URLS[variant], path, f"MediaPipe-Gesichtsmodell ({variant}-range)")


def _landmarker_path(cache_root: Path) -> Path:
    return _download(LANDMARKER_URL, cache_root / "models" / "face_landmarker.task", "MediaPipe-FaceLandmarker")


def _tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Ganzes Bild plus überlappende quadratische Kacheln (x, y, w, h) bei Querformat.

    Das Full-Range-Modell skaliert jedes Bild auf 192 px – in einer Totale mit mehreren
    Personen werden Gesichter dabei zu klein. Kacheln vergrößern sie effektiv.
    """
    regions = [(0, 0, width, height)]
    side = int(height * TILE_SIZE)
    if width <= height or side < 200:
        return regions
    step = int(side * 0.66)
    ys = sorted({*range(0, height - side, step), height - side})
    xs = sorted({*range(0, width - side, step), width - side})
    regions += [(x, y, side, side) for y in ys for x in xs]
    return regions


def _mouth_open(landmarks) -> float | None:
    """Innerer Lippenabstand (Punkte 13/14) relativ zum Augenabstand (33/263)."""
    def dist(a, b) -> float:
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    eyes = dist(landmarks[33], landmarks[263])
    return dist(landmarks[13], landmarks[14]) / eyes if eyes > 1e-4 else None


def detect_faces(video: Path, start: float, end: float, cfg: CropConfig, cache_root: Path) -> Frames:
    """Tastet den Clip ab und gibt pro Sample alle Gesichter (mit Mundöffnung) zurück."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    det_options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(_model_path(cache_root, cfg.face_model))),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=cfg.min_detection_confidence,
    )
    landmarker = None
    if cfg.active_speaker:
        try:
            lm_options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(_landmarker_path(cache_root))),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.2,
                min_face_presence_confidence=0.2,
            )
            landmarker = vision.FaceLandmarker.create_from_options(lm_options)
        except Exception as exc:  # Download- oder Modellfehler -> ohne Sprechererkennung weiter
            log.warning("FaceLandmarker nicht verfügbar (%s) – folge dem größten Gesicht.", exc)

    def to_image(bgr):
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV kann {video} nicht öffnen")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    regions = _tiles(frame_w, frame_h)
    step = max(1, round(fps / cfg.sample_fps))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)

    frames: Frames = []
    try:
        with vision.FaceDetector.create_from_options(det_options) as detector:
            frame_idx = 0
            while True:
                pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if pos > end:
                    break
                if frame_idx % step:
                    if not cap.grab():
                        break
                    frame_idx += 1
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1

                faces: list[FaceObs] = []
                use_tiles = len(frames) % TILE_EVERY == 0
                for x, y, w, h in regions if use_tiles else regions[:1]:
                    tile = frame if (w, h) == (frame_w, frame_h) else frame[y : y + h, x : x + w]
                    for d in detector.detect(to_image(tile)).detections:
                        b = d.bounding_box
                        faces.append(FaceObs(x + b.origin_x + b.width / 2, y + b.origin_y + b.height / 2,
                                             max(b.width, b.height)))
                faces = merge_detections(faces)

                if landmarker is not None:
                    for f in faces:
                        half = f.size * LANDMARK_MARGIN / 2
                        x0, y0 = int(max(0, f.cx - half)), int(max(0, f.cy - half))
                        x1, y1 = int(min(frame_w, f.cx + half)), int(min(frame_h, f.cy + half))
                        if x1 - x0 < 16 or y1 - y0 < 16:
                            continue
                        crop = cv2.resize(frame[y0:y1, x0:x1], (LANDMARK_INPUT, LANDMARK_INPUT),
                                          interpolation=cv2.INTER_CUBIC)
                        result = landmarker.detect(to_image(crop))
                        if result.face_landmarks:
                            f.mouth = _mouth_open(result.face_landmarks[0])
                frames.append((max(0.0, pos - start), faces))
    finally:
        cap.release()
        if landmarker is not None:
            landmarker.close()
    return frames


@contextlib.contextmanager
def _quiet_native_stderr() -> Iterator[None]:
    """Unterdrückt die C++-Logausgaben von MediaPipe/LiteRT (außer bei --verbose)."""
    if log.isEnabledFor(logging.DEBUG):
        yield
        return
    try:
        fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):  # z. B. in Tests ohne echtes stderr
        yield
        return
    sys.stderr.flush()
    saved = os.dup(fd)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), fd)
            yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, fd)
        os.close(saved)


def plan_crop(video: Path, start: float, end: float, width: int, height: int, cfg: CropConfig,
              cache_root: Path, words: list[tuple[float, float, str]] | None = None) -> CropPlan:
    """Erstellt den Crop-Plan; fällt bei Problemen still auf Center-Crop zurück.

    `words`: Wörter (Start, Ende, Text) relativ zum Clipstart aus dem Original-Transkript.
    Daraus entstehen die Sprechintervalle (nur dort zählt Lippenbewegung – Kauen oder Lachen
    in Pausen wird ignoriert), die Äußerungsgrenzen (siehe `phrase_starts`) und – zusammen
    mit dem Ton – die Sprecher-Turns (siehe `voice.speaker_turns`).
    """
    plan = center_plan(width, height)
    if not cfg.face_tracking or plan.crop_w >= width:
        return plan
    try:
        _model_path(cache_root, cfg.face_model)  # Download außerhalb der Umleitung (Fehler sichtbar)
        with _quiet_native_stderr():
            frames = detect_faces(video, start, end, cfg, cache_root)
    except ImportError:
        log.warning("MediaPipe/OpenCV nicht installiert – nutze Center-Crop (pip install 'ytclips[face]').")
        return plan
    except Exception as exc:  # Modell-Download, Codec-Probleme, …
        log.warning("Gesichtstracking fehlgeschlagen (%s) – nutze Center-Crop.", exc)
        return plan

    hits = sum(1 for _, faces in frames if faces)
    if not frames or hits / len(frames) < 0.2:
        log.info("Kaum Gesichter erkannt (%d/%d Samples) – nutze Center-Crop.", hits, len(frames))
        return plan

    speech = [(s, e) for s, e, _ in words] if words is not None else None
    phrases = phrase_starts(words) if words else None
    turns = None
    if words and cfg.active_speaker and cfg.voice_diarization:
        from . import voice

        try:
            turns = voice.speaker_turns(video, start, end, words, cache_root)
            log.info("Stimmanalyse: %d Stimme(n), %d Sprecher-Turns.", len({v for *_, v in turns}), len(turns))
        except Exception as exc:  # Modell-Download, onnxruntime fehlt, …
            log.warning("Stimmanalyse fehlgeschlagen (%s) – Sprecher nur über die Lippen.", exc)

    assign_tracks(frames)
    stitch_tracks(frames)
    samples, cuts = choose_speaker(
        frames, speech, switch_after=cfg.speaker_switch_seconds, min_shot=cfg.min_shot_seconds,
        phrases=phrases, turns=turns,
    )
    keyframes = smooth_track(samples, width, plan.crop_w, cfg.deadzone, cuts=cuts)
    with_mouth = any(f.mouth is not None for _, faces in frames for f in faces)
    plan.keyframes = keyframes
    plan.mode = ("voice" if turns else "speaker") if with_mouth else "face"
    log.info("Gesichtstracking (%s): %d/%d Samples mit Gesicht, %d Sprecherwechsel, %d Keyframes.",
             plan.mode, hits, len(frames), len(cuts), len(keyframes))
    return plan
