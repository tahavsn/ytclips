# ytclips

Open-Source-Tool, das YouTube-Videos (oder lokale Videodateien) automatisch in **vertikale Short-Clips
(9:16, 1080×1920)** mit **eingebrannten deutschen Untertiteln** im TikTok-Stil umwandelt – fertig für
YouTube Shorts, Instagram Reels und TikTok.

```
YouTube-URL ──► Download ──► Transkription ──► Übersetzung ──► Clip-Auswahl ──► 9:16-Crop ──► Untertitel ──► MP4
               (yt-dlp)    (faster-whisper)   (Claude API)    (Claude API)    (MediaPipe)    (ASS/libass)   (ffmpeg)
```

**Ausgabe:** N fertige MP4-Clips (30–60 s) mit Hook-Überschrift plus `clips.json` mit Start/Ende, Titel,
Thema, Hook und Begründung der Auswahl. Mit `--clips auto` bestimmt das Tool die Anzahl selbst – ideal für
Podcasts und lange Videos.

## Features

- **Download** in bester Qualität per [yt-dlp](https://github.com/yt-dlp/yt-dlp) – oder lokale Datei als Eingabe
- **Transkription** mit [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`large-v3`,
  Wort-Zeitstempel, automatische Spracherkennung, VAD)
- **Übersetzung** ins Deutsche per Claude API – kurze, gut lesbare Untertitel (max. 2 Zeilen à ~42 Zeichen),
  Zeitstempel bleiben erhalten
- **Clip-Auswahl** per Claude: starker Hook, in sich abgeschlossen, 30–60 s, Schnitt immer an Satzgrenzen
- **Auto-/Podcast-Modus** (`--clips auto`): Claude gliedert das Video in Themen und schneidet so viele
  Clips, wie die Themen hergeben – du musst die Anzahl nicht vorher kennen. Lange Videos werden in
  überlappenden Abschnitten analysiert, damit auch mehrstündige Podcasts zuverlässig funktionieren
- **Hook-Überschrift**: der generierte Titel wird in den ersten 5 Sekunden oben im Video eingeblendet –
  mit „?“ oder „!“ und passenden Farb-Emojis, innerhalb der Safe Zone von TikTok, Reels und Shorts
- **Sprechererkennung** aus Stimme + Lippen: die Kamera folgt der Person, **die gerade spricht**.
  Stimmabdrücke (WeSpeaker, ONNX) erkennen, *wann* jemand anderes spricht und welche Sätze zur selben
  Person gehören; die Lippenbewegung (MediaPipe) ordnet jeder Stimme ihr Gesicht zu – gemittelt über den
  ganzen Clip, sodass lachende oder nickende Zuhörer die Kamera nicht stehlen. Wer dauerhaft im Profil sitzt
  (Lippen nicht messbar), bekommt die Stimme, die sonst niemandem gehört. Bei Podcast-Runden wird wie bei
  einer Bildregie hart geschnitten – genau am Beginn des neuen Satzes. Verdeckt eine Einblendung den
  Sprecher, bleibt die Kamera bei ihm. Ohne Stimmmodell: reine Lippen-Erkennung mit Hysterese.
  Ruhige „Deadzone-Kamera“ innerhalb einer Einstellung, Fallback: Center-Crop
- **Untertitel im TikTok-Stil**: große Schrift, dicke Outline, unteres Drittel,
  **Wort-für-Wort-Highlighting**
- **Export** als H.264/AAC-MP4 (High Profile, yuv420p, 30 fps, `faststart`, Lautheit auf −14 LUFS normalisiert)
- **Cache** für Transkript, Übersetzung und Auswahl – Re-Runs sind schnell und kosten keine API-Tokens
- **Offline-Modus** (`--selector heuristic --no-translate`) ganz ohne API-Key

## Installation

### 1. Voraussetzungen

- **Python 3.11+**
- **ffmpeg** (mit libass – bei allen gängigen Builds dabei)

| System | Befehl |
| --- | --- |
| Ubuntu/Debian | `sudo apt install ffmpeg` |
| macOS (Homebrew) | `brew install ffmpeg` |
| Windows | `winget install ffmpeg` oder [ffmpeg.org](https://ffmpeg.org/download.html) (Ordner `bin` zum `PATH` hinzufügen) |

Prüfen: `ffmpeg -version` und `ffmpeg -filters | grep ass`.

> **Linux-Server ohne Desktop:** MediaPipe benötigt `libEGL`/`libGLES`:
> `sudo apt install libegl1 libgles2`. Fehlen sie, fällt das Tool automatisch auf Center-Crop zurück.

### 2. Paket installieren

```bash
git clone https://github.com/tahavsn/ytclips.git
cd ytclips
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[face]"         # ohne Gesichtstracking: pip install -e .
```

### 3. API-Key hinterlegen

```bash
cp .env.example .env
# .env öffnen und ANTHROPIC_API_KEY=sk-ant-... eintragen
```

Den Key bekommst du in der [Claude Console](https://console.anthropic.com/). Ohne Key funktioniert nur
der Offline-Modus.

### Optional: GPU

faster-whisper nutzt automatisch CUDA, wenn verfügbar (cuBLAS + cuDNN nötig, siehe
[faster-whisper-Doku](https://github.com/SYSTRAN/faster-whisper#gpu)). `large-v3` auf der CPU
funktioniert, ist aber langsam – für schnelle Tests `--whisper-model small` verwenden.

## Nutzung

```bash
ytclips run <youtube-url|datei> [OPTIONEN]
```

| Option | Beschreibung | Standard |
| --- | --- | --- |
| `-n, --clips` | Anzahl der Clips (1–50) oder `auto` (nach Themen, siehe unten) | 5 |
| `-l, --lang` | Zielsprache der Untertitel | `de` |
| `-o, --output` | Ausgabeordner | `./out` |
| `-c, --config` | Pfad zu einer `config.yaml` | `./config.yaml`, falls vorhanden |
| `--min-len` / `--max-len` | Clip-Länge in Sekunden | 30 / 60 |
| `--whisper-model` | faster-whisper-Modell (`tiny` … `large-v3`) | `large-v3` |
| `--source-lang` | Quellsprache erzwingen (statt Auto-Erkennung) | – |
| `--selector` | `claude` oder `heuristic` (offline) | `claude` |
| `--no-translate` | Untertitel in Originalsprache | aus |
| `--no-hook-title` | Keine Hook-Überschrift einblenden | aus |
| `--no-face-tracking` | Kamera springt zwischen Personen hin und her | `crop.speaker_switch_seconds` / `crop.min_shot_seconds` erhöhen |
| Kamera bleibt zu lange beim falschen Sprecher | `crop.speaker_switch_seconds` verringern (z. B. 0.5) |
| Immer Center-Crop | aus |
| `--no-cache` | Zwischenergebnisse neu berechnen | aus |
| `-v, --verbose` | Ausführliche Logs | aus |

### Beispiele

```bash
# 5 Clips mit deutschen Untertiteln aus einem englischen Video
ytclips run "https://www.youtube.com/watch?v=VIDEO_ID" --clips 5 --lang de --output ./out

# Lokale Datei, 3 kurze Clips, schnelles Whisper-Modell
ytclips run ./podcast.mp4 -n 3 --min-len 20 --max-len 40 --whisper-model small

# Podcast: Anzahl automatisch nach Themen bestimmen
ytclips run "https://www.youtube.com/watch?v=PODCAST_ID" --clips auto

# Eigene Optik über eine Konfigurationsdatei
ytclips run "https://youtu.be/VIDEO_ID" -c config.yaml

# Komplett offline (ohne API-Key): Heuristik statt Claude, Untertitel in Originalsprache
ytclips run ./video.mp4 --selector heuristic --no-translate
```

### Auto-/Podcast-Modus

Bei langen Videos weißt du vorher nicht, wie viele gute Clips drinstecken. Mit `--clips auto`
entscheidet der Inhalt:

1. Claude geht das Transkript chronologisch durch und gliedert es in **Themen**.
2. Für jedes Thema, das einen eigenständigen, starken Clip hergibt, wird der beste Abschnitt gewählt
   (bei langen, ergiebigen Themen auch zwei oder drei mit unterschiedlichen Aussagen).
3. Smalltalk, Organisatorisches, Werbung und Wiederholungen fallen weg.
4. Die Clips werden **chronologisch** nummeriert; das Thema steht in `clips.json` und in der Übersicht.

Videos länger als ca. 37 Minuten werden in Abschnitte à 30 Minuten (`clips.chunk_minutes`) zerlegt.
Die Abschnitte überlappen sich um mehr als eine Clip-Länge, sodass kein Clip an einer Grenze verloren
geht; spätere Abschnitte kennen die bereits gewählten Themen und wiederholen sie nicht. Das gilt auch
für eine feste Anzahl (`--clips 5`): Dann werden die stärksten Clips aus allen Abschnitten genommen.

Mit `--selector heuristic` (offline) gibt es keine Themenerkennung – dort wird grob ein Clip pro
5 Minuten Video erzeugt.

### Hook-Überschrift

Jeder Clip bekommt den generierten Titel als Überschrift für die ersten 5 Sekunden oben im Bild
(schwarze Schrift auf weißer Fläche, mit Ein-/Ausblendung). Claude schreibt den Titel direkt in der
Untertitelsprache als kurze, neugierig machende Zeile – mit „?“ bei Fragen, sonst „!“, und ein bis zwei
passenden Emojis am Ende („Ist Vibe Coding echtes Programmieren? 🤔“). Fehlt das Satzzeichen, wird es
automatisch ergänzt.

Weil libass keine Farb-Emojis zeichnen kann, wird die Überschrift mit Pillow als Bild gerendert
(Untertitelschrift + „Apple Color Emoji“ bzw. „Noto Color Emoji“) und beim Export eingeblendet. Ist
keine passende Schrift zu finden, kommt die Überschrift wie früher aus der ASS-Datei – ohne Emojis.

Die Standardposition liegt in der **Safe Zone** aller drei Plattformen: unterhalb der oberen ~250 px
(Tabs, Suche, Kamera-Icon) und mit Seitenrand, sodass weder die Aktions-Buttons rechts noch die
Untertitel unten kollidieren. Zu lange Titel werden ausgeglichen umgebrochen (max. 3 Zeilen) und bei
Bedarf verkleinert. Abschalten mit `--no-hook-title`, anpassen über `hook_title.*` in der `config.yaml`.

### Ausgabe

```
out/<video-id>/
├── clip_01_warum-90-prozent-scheitern.mp4
├── clip_01_warum-90-prozent-scheitern.ass   # Untertitel (zum Nachbearbeiten)
├── clip_02_….mp4
├── …
└── clips.json
```

`clips.json` (gekürzt):

```json
{
  "source": { "id": "VIDEO_ID", "title": "…", "url": "https://…", "duration": 1834.2 },
  "source_language": "en",
  "subtitle_language": "de",
  "selector": "claude",
  "mode": "fixed",
  "model": "claude-opus-5-5",
  "clips": [
    {
      "index": 1,
      "file": "clip_01_warum-90-prozent-scheitern.mp4",
      "start": 312.45,
      "end": 359.8,
      "duration": 47.35,
      "title": "Warum 90 % scheitern",
      "hook": "Fast alle machen diesen einen Fehler …",
      "reason": "Starker Einstieg mit Frage, klare Pointe am Ende, ohne Kontext verständlich.",
      "score": 92,
      "topic": "Scheitern als Gründer",
      "subtitle_file": "clip_01_warum-90-prozent-scheitern.ass",
      "crop_mode": "voice"
    }
  ]
}
```

## Konfiguration

Alle Einstellungen sind optional. Kopiere [`config.example.yaml`](config.example.yaml) nach `config.yaml`
und passe an, was du brauchst. Reihenfolge: Defaults → `config.yaml` → CLI-Optionen.

```yaml
subtitles:
  font: "Montserrat ExtraBold"  # muss installiert sein – oder fonts_dir setzen
  fonts_dir: ./fonts            # Ordner mit .ttf/.otf
  font_size: 82
  text_color: "#FFFFFF"
  highlight_color: "#FFE400"    # Farbe des gerade gesprochenen Worts
  outline: 6
  margin_v: 480                 # Abstand vom unteren Rand -> unteres Drittel
  max_chars_per_line: 20        # Zeilenlänge im Video (große Schrift)
  uppercase: false

hook_title:
  enabled: true
  duration: 5                   # Sekunden ab Clipbeginn
  font_size: 70
  text_color: "#000000"
  box_color: "#FFFFFF"          # Fläche hinter dem Text (box: false -> Outline in dieser Farbe)
  margin_v: 290                 # Abstand vom oberen Rand -> Safe Zone

clips:
  count: 5                      # oder: auto
  min_seconds: 30
  max_seconds: 60
  chunk_minutes: 30             # Abschnittslänge bei langen Videos

whisper:
  model: large-v3
```

**Zwei Zeilenlängen?** `translation.max_chars_per_line` (42) ist die Lesbarkeitsregel für die
Übersetzung: ein Segment passt in 2 × 42 Zeichen. `subtitles.max_chars_per_line` (20) bestimmt den
Umbruch im 9:16-Video: Bei großer Schrift passen nur ~20 Zeichen in eine Zeile, deshalb wird ein
Segment auf mehrere kurze „Seiten“ verteilt.

## Wie es funktioniert

| Modul | Aufgabe |
| --- | --- |
| `download.py` | yt-dlp lädt bestes Video + Audio und muxt es als MP4; lokale Dateien werden direkt verwendet |
| `transcribe.py` | faster-whisper mit Wort-Zeitstempeln; danach Neusegmentierung an Satzenden/Pausen (≤ 7 s, ≤ 84 Zeichen) |
| `translate.py` | Batches nummerierter Segmente → Claude (Structured Outputs). Fehlende Zeilen werden nachgefragt. Die Wortzeiten der Übersetzung werden auf die Sprechintervalle des Originals verteilt |
| `select.py` | Claude wählt Clips über **Segment-ids**, damit jeder Schnitt auf einer Segmentgrenze liegt – im Auto-Modus pro Thema. Lange Transkripte werden in überlappende Abschnitte zerlegt. `parse_selection` validiert, zieht Start/Ende auf Satzgrenzen, korrigiert die Länge und filtert Überlappungen |
| `crop.py` | MediaPipe-Gesichtserkennung mit 8 fps (plus Kacheln für kleine Gesichter in Totalen), FaceLandmarker misst die Mundöffnung jedes Gesichts. Gesichter werden zu Tracks verbunden; wer während Sprache die Lippen – relativ zur eigenen Ruhe-Mundöffnung – am stärksten bewegt, bekommt die Kamera. Danach Median-Glättung und Deadzone-Kamera → zeitabhängige ffmpeg-`crop`-Expression |
| `subtitles.py` | Wörter → Seiten (≤ 2 Zeilen) → ein ASS-Event pro Wort mit hervorgehobenem aktivem Wort; Fallback für die Hook-Überschrift als eigener Style oben |
| `hookcard.py` | rendert die Hook-Überschrift mit Farb-Emojis als PNG (Pillow), das `export.py` mit Fade einblendet |
| `export.py` | ein ffmpeg-Durchlauf: Schnitt, Crop, Skalierung auf 1080×1920, Untertitel einbrennen, Encoding |
| `pipeline.py` | verbindet alles, nutzt den Cache in `.cache/ytclips/<video-id>/` |

Claude wird als `claude-opus-5-5` mit adaptivem Thinking und Structured Outputs angesprochen. Falls
eine Anfrage von den Sicherheitsklassifikatoren abgelehnt wird, übernimmt serverseitig automatisch ein
Fallback-Modell (`fallbacks: "default"`). Modell und Effort sind über `llm.*` in der `config.yaml`
einstellbar.

## Entwicklung

```bash
pip install -e ".[face,dev]"
pytest
```

Die Unit-Tests decken das Parsen der Clip-Auswahl, die Untertitel-Formatierung, Crop-Glättung,
Übersetzungslogik (mit Fake-LLM), Konfiguration und den ffmpeg-Befehl ab. Sie brauchen weder Netzwerk
noch API-Key.

## Fehlerbehebung

| Problem | Lösung |
| --- | --- |
| `'ffmpeg' wurde nicht gefunden` | ffmpeg installieren und in den `PATH` aufnehmen |
| `ANTHROPIC_API_KEY ist nicht gesetzt` | `.env` anlegen oder Offline-Modus nutzen |
| Download schlägt fehl | `pip install -U yt-dlp` (YouTube ändert sich häufig) |
| Transkription sehr langsam | `--whisper-model small` oder GPU nutzen |
| Untertitel in falscher Schrift | Schrift installieren oder `subtitles.fonts_dir` setzen |
| Immer Center-Crop | `pip install -e ".[face]"`, unter Linux `libegl1 libgles2` installieren, mit `-v` Logs prüfen |

## Roadmap

- [x] Aktiver Sprecher: bei mehreren Personen auf den Sprechenden schneiden (Lippenbewegung)
- [x] Audio-Diarisierung (Stimmabdrücke), auch für Sprecher im Profil
- [ ] Stimmen über das ganze Video statt pro Clip zuordnen (robuster bei sehr kurzen Einwürfen)
- [ ] Split-Screen-Layout für Podcasts mit zwei Personen
- [ ] Blur-Hintergrund statt Crop für Inhalte ohne Personen (Screencasts, Folien)
- [ ] Emojis und Keyword-Hervorhebung in den Untertiteln
- [ ] Automatische Titel/Beschreibungen/Hashtags pro Plattform
- [x] Hook-Text-Overlay in den ersten Sekunden
- [x] Automatische Clip-Anzahl nach Themen (Podcast-Modus)
- [ ] Batch-Verarbeitung von Playlists und Kanälen
- [ ] Web-Oberfläche zum Vorschauen und Feinjustieren der Schnitte
- [ ] Direkter Upload zu YouTube/TikTok/Instagram
- [ ] Docker-Image mit GPU-Support

## Rechtliches

Lade nur Videos herunter und verarbeite nur Inhalte, für die du die Rechte hast oder deren Nutzung
erlaubt ist. Beachte die Nutzungsbedingungen von YouTube.

Die Modelle für Gesichts- und Sprechererkennung (MediaPipe, WeSpeaker ResNet34) werden beim ersten Lauf
von ihren offiziellen Quellen geladen und unterliegen deren Lizenzen (siehe jeweilige Modellseite).

## Lizenz

[MIT](LICENSE)
