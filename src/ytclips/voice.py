"""Wer spricht wann? Sprecher-Diarisierung über Stimmabdrücke (Speaker Embeddings).

Die Lippenmessung allein reicht bei Gesprächsrunden nicht: Zuhörer lachen oder nicken
(Lippen bewegen sich, ohne dass sie sprechen), und wer im Profil sitzt, ist für den
FaceLandmarker unsichtbar. Die Stimme verrät dagegen zuverlässig, *wann* jemand anderes
spricht und *welche* Äußerungen zur selben Person gehören.

Ablauf:
1. Audio des Clips (16 kHz mono) in überlappende Fenster teilen (1,5 s, Schritt 0,25 s).
2. Pro Fenster einen Stimmabdruck berechnen (WeSpeaker ResNet34, ONNX).
3. Fenster mit Sprache per Average-Linkage-Clustering zu Stimmen gruppieren.
4. Jedes Wort der Stimme zuordnen, deren Abdruck am besten zu den Fenstern um das Wort
   passt; daraus Sprecherwechsel ("Turns"). Sehr kurze Turns (Zwischenrufe, Mischfenster
   an Übergängen) gehen im Nachbarn auf.

Welche Stimme zu welchem Gesicht gehört, entscheidet `crop` (über die Lippenbewegung,
gemittelt über den ganzen Clip).
"""

from __future__ import annotations

import logging
import subprocess
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

MODEL_URL = (
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx"
)
SAMPLE_RATE = 16000
WINDOW = 1.5  # Sekunden pro Stimmabdruck
HOP = 0.25
# Fenster gilt als Sprache, wenn so viel davon von Wörtern bedeckt ist
MIN_SPEECH_COVER = 0.6
# Zwei Gruppen gehören zur selben Stimme, wenn ihre Fenster im Mittel mindestens so ähnlich
# sind (Kosinus). Gemessen: dieselbe Person 0,4–0,8, verschiedene Personen 0,0–0,2.
MERGE_SIMILARITY = 0.3
MIN_VOICE_SECONDS = 2.0  # kleinere Gruppen sind meist Mischfenster an Sprecherwechseln
MIN_TURN = 1.0  # kürzere Turns werden dem Nachbarn zugeschlagen

Word = tuple[float, float, str]
Turn = tuple[float, float, int]  # (Start, Ende, Stimme) relativ zum Clipstart


def model_path(cache_root: Path) -> Path:
    path = cache_root / "models" / "wespeaker_voxceleb_resnet34_LM.onnx"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Lade Stimmmodell (WeSpeaker ResNet34) …")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


def load_audio(video: Path, start: float, duration: float):
    import numpy as np

    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32)


def _mel_bank(n_fft: int = 512, n_mels: int = 80, low: float = 20.0, high: float = 8000.0):
    import numpy as np

    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    edges = np.linspace(mel(low), mel(high), n_mels + 2)
    freqs = mel(np.arange(n_fft // 2 + 1) * SAMPLE_RATE / n_fft)
    bank = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for i in range(n_mels):
        lo, mid, hi = edges[i : i + 3]
        bank[i] = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None)
    return bank


_MEL = None


def fbank(samples):
    """80-dim Log-Mel-Filterbank wie Kaldi (25 ms/10 ms, Povey-Fenster), mittelwertfrei."""
    import numpy as np

    global _MEL
    if _MEL is None:
        _MEL = _mel_bank()
    win_len, shift = 400, 160
    if len(samples) < win_len:
        return None
    n = 1 + (len(samples) - win_len) // shift
    frames = samples[np.arange(win_len)[None, :] + shift * np.arange(n)[:, None]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1], frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)
    window = np.power(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win_len) / (win_len - 1)), 0.85)
    power = np.abs(np.fft.rfft(frames * window, 512)) ** 2
    feats = np.log(np.maximum(power @ _MEL.T, 1.19e-7))
    return (feats - feats.mean(axis=0)).astype(np.float32)


def embed_windows(samples, model: Path, starts: list[float]):
    """Normierter Stimmabdruck pro Fenster (Zeilen)."""
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    out = []
    for s in starts:
        chunk = samples[int(s * SAMPLE_RATE) : int((s + WINDOW) * SAMPLE_RATE)]
        e = sess.run(None, {"feats": fbank(chunk)[None]})[0][0]
        out.append(e / (np.linalg.norm(e) + 1e-9))
    return np.stack(out)


def cluster(emb, threshold: float = MERGE_SIMILARITY) -> list[int]:
    """Average-Linkage-Clustering (Kosinus-Ähnlichkeit) – Label pro Zeile."""
    import numpy as np

    sim = emb @ emb.T
    groups = [[i] for i in range(len(emb))]
    # Summen der Ähnlichkeiten zwischen Gruppen inkrementell pflegen (O(n²) pro Schritt)
    total = sim.copy()
    while len(groups) > 1:
        sizes = np.array([len(g) for g in groups], float)
        avg = total / np.outer(sizes, sizes)
        np.fill_diagonal(avg, -np.inf)
        a, b = np.unravel_index(np.argmax(avg), avg.shape)
        if avg[a, b] < threshold:
            break
        a, b = min(a, b), max(a, b)
        groups[a] += groups.pop(b)
        total[a, :] += total[b, :]
        total[:, a] += total[:, b]
        total = np.delete(np.delete(total, b, axis=0), b, axis=1)
    labels = [0] * len(emb)
    for g, idx in enumerate(groups):
        for i in idx:
            labels[i] = g
    return labels


def _speech_cover(start: float, words: list[Word]) -> float:
    return sum(max(0.0, min(e, start + WINDOW) - max(s, start)) for s, e, _ in words)


def turns_from_embeddings(starts: list[float], emb, words: list[Word]) -> list[Turn]:
    """Fenster-Abdrücke + Wörter -> Sprecher-Turns."""
    import numpy as np

    if not words or len(starts) == 0:
        return []
    starts_arr = np.asarray(starts)
    speechy = np.array([_speech_cover(s, words) >= MIN_SPEECH_COVER * WINDOW for s in starts])
    if speechy.sum() < 2:
        return [(words[0][0], words[-1][1], 0)]
    labels = np.array(cluster(emb[speechy]))
    counts = np.bincount(labels)
    voices = [k for k in range(len(counts)) if counts[k] * HOP >= MIN_VOICE_SECONDS] or [int(np.argmax(counts))]
    centroids = np.stack([emb[speechy][labels == k].mean(axis=0) for k in voices])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    # Wort -> Stimme: mittlere Ähnlichkeit der Fenster, die die Wortmitte enthalten
    turns: list[list] = []
    for s, e, _ in words:
        mid = (s + e) / 2
        cover = (starts_arr <= mid) & (starts_arr + WINDOW >= mid)
        if not cover.any():
            cover = np.abs(starts_arr + WINDOW / 2 - mid) == np.abs(starts_arr + WINDOW / 2 - mid).min()
        voice = int(np.argmax((emb[cover] @ centroids.T).mean(axis=0)))
        if turns and turns[-1][2] == voice:
            turns[-1][1] = e
        else:
            turns.append([s, e, voice])
    return _merge_short(turns)


def _merge_short(turns: list[list]) -> list[Turn]:
    """Kurze Turns dem längeren Nachbarn zuschlagen (kürzester zuerst), Gleiche verbinden."""
    turns = [list(t) for t in turns]
    while len(turns) > 1:
        short = [i for i, (s, e, _) in enumerate(turns) if e - s < MIN_TURN]
        if not short:
            break
        i = min(short, key=lambda k: turns[k][1] - turns[k][0])
        if i == 0:
            j = 1
        elif i == len(turns) - 1:
            j = i - 1
        else:
            prev_len = turns[i - 1][1] - turns[i - 1][0]
            next_len = turns[i + 1][1] - turns[i + 1][0]
            j = i + 1 if next_len > prev_len else i - 1
        turns[i][2] = turns[j][2]
        merged: list[list] = []
        for t in turns:
            if merged and merged[-1][2] == t[2]:
                merged[-1][1] = t[1]
            else:
                merged.append(t)
        turns = merged
    return [(round(s, 3), round(e, 3), v) for s, e, v in turns]


def speaker_turns(video: Path, start: float, end: float, words: list[Word], cache_root: Path) -> list[Turn]:
    """Sprecher-Turns eines Clips; `words` relativ zum Clipstart."""
    if not words:
        return []
    duration = end - start
    samples = load_audio(video, start, duration)
    last = max(0.0, len(samples) / SAMPLE_RATE - WINDOW)
    starts = [i * HOP for i in range(int(last / HOP) + 1)]
    if not starts:
        return []
    emb = embed_windows(samples, model_path(cache_root), starts)
    return turns_from_embeddings(starts, emb, words)
