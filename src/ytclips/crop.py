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
TRANSITION = 0.35  # Sekunden für einen Kameraschwenk
CUT_THRESHOLD = 0.25  # Sprung > 25 % der Bildbreite = Szenenwechsel -> harter Schnitt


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


def mouth_activity(frames: Frames, window: float = 0.6, max_step: float = 0.35) -> list[dict[int, float]]:
    """Lippenbewegung pro Sample und Track: mittlere |Änderung der Mundöffnung| im Fenster ±window.

    Sprechende bewegen die Lippen ständig, Zuhörende kaum – die Änderung ist robuster als
    die Öffnung selbst (manche Menschen haben den Mund in Ruhe leicht offen).
    """
    series: dict[int, list[tuple[float, float]]] = {}
    for t, faces in frames:
        for f in faces:
            if f.mouth is not None:
                series.setdefault(f.track, []).append((t, f.mouth))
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


def is_speaking(t: float, speech: list[tuple[float, float]], pad: float = 0.25) -> bool:
    return any(s - pad <= t <= e + pad for s, e in speech)


def choose_speaker(
    frames: Frames,
    speech: list[tuple[float, float]] | None = None,
    switch_after: float = 0.8,
    min_shot: float = 1.5,
    dominance: float = 1.5,
) -> tuple[list[tuple[float, float | None]], set[float]]:
    """Bestimmt pro Sample die x-Mitte des aktiven Sprechers.

    Gibt (samples, cuts) zurück: samples wie bei `smooth_track`, cuts = Sample-Zeiten,
    an denen auf einen anderen Sprecher geschnitten wird.

    - Ein Track "führt", wenn seine Lippenbewegung während Sprache über `MIN_ACTIVITY` liegt
      und mindestens `dominance`-mal so groß ist wie die des Zweitplatzierten.
    - Gewechselt wird erst, wenn ein anderer Track `switch_after` Sekunden am Stück führt;
      der Schnitt wird auf den Beginn dieser Phase vorverlegt (die Analyse läuft offline).
    - Vertrauensvorschuss: Ist der aktuelle Sprecher sichtbar, aber nicht messbar (z. B. im
      Profil – dann findet der Landmarker keine Lippen), zählt das nicht als Beleg für einen
      Wechsel. Sonst würde die Kamera genau dann wegspringen, wenn er sich zur Seite dreht.
    - Nach einem Schnitt bleibt die Einstellung mindestens `min_shot` Sekunden.
    - Verschwindet der aktuelle Track (Kameraschnitt), übernimmt der beste sichtbare.
    """
    if not frames:
        return [], set()
    activity = mouth_activity(frames)
    times = [t for t, _ in frames]

    # 1. Führenden Track pro Sample bestimmen (None = unklar / niemand spricht)
    leaders: list[int | None] = []
    for (t, faces), scores in zip(frames, activity):
        leader = None
        if scores and (speech is None or is_speaking(t, speech)):
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            best_tid, best = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            if best >= MIN_ACTIVITY and best >= dominance * second:
                leader = best_tid
        leaders.append(leader)

    def visible(i: int) -> dict[int, FaceObs]:
        return {f.track: f for f in frames[i][1]}

    def evidence(j: int, cand: int, cur: int | None) -> bool:
        """Belegt Sample j einen Wechsel von `cur` zu `cand`?"""
        if leaders[j] != cand:
            return False
        return cur not in visible(j) or cur in activity[j]

    def fallback(i: int) -> int | None:
        """Ohne klaren Sprecher: größtes sichtbares Gesicht."""
        faces = frames[i][1]
        return max(faces, key=lambda f: f.size).track if faces else None

    # 2. Mit Hysterese einen Track pro Sample festlegen
    current: int | None = next((tid for tid in leaders if tid is not None), None)
    if current is None or current not in visible(0):
        current = leaders[0] if leaders[0] is not None else fallback(0)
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
        elif t - last_seen > 0.5 and vis:
            # Aktueller Sprecher nicht mehr im Bild (z. B. Kameraschnitt)
            current = leaders[i] if leaders[i] in vis else fallback(i)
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

    # 3. Track -> x-Position (bei kurzzeitig fehlender Erkennung: letzte bekannte)
    samples: list[tuple[float, float | None]] = []
    last_x: dict[int, float] = {}
    for idx, (t, faces) in enumerate(frames):
        for f in faces:
            last_x[f.track] = f.cx
        tid = chosen[idx]
        samples.append((t, last_x.get(tid) if tid is not None else None))
    return samples, cuts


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
              cache_root: Path, speech: list[tuple[float, float]] | None = None) -> CropPlan:
    """Erstellt den Crop-Plan; fällt bei Problemen still auf Center-Crop zurück.

    `speech`: Sprechintervalle relativ zum Clipstart (aus den Wort-Zeitstempeln). Nur in
    diesen Momenten zählt Lippenbewegung – Kauen oder Lachen in Pausen wird ignoriert.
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

    assign_tracks(frames)
    samples, cuts = choose_speaker(
        frames, speech, switch_after=cfg.speaker_switch_seconds, min_shot=cfg.min_shot_seconds
    )
    keyframes = smooth_track(samples, width, plan.crop_w, cfg.deadzone, cuts=cuts)
    with_mouth = any(f.mouth is not None for _, faces in frames for f in faces)
    plan.keyframes = keyframes
    plan.mode = "speaker" if with_mouth else "face"
    log.info("Gesichtstracking (%s): %d/%d Samples mit Gesicht, %d Sprecherwechsel, %d Keyframes.",
             plan.mode, hits, len(frames), len(cuts), len(keyframes))
    return plan
