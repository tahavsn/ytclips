import pytest

from ytclips.config import SubtitleConfig
from ytclips.models import Transcript
from ytclips.subtitles import (
    build_pages,
    clip_words,
    escape_text,
    format_time,
    hex_to_ass,
    render_ass,
)

from .conftest import make_segment, make_words


@pytest.mark.parametrize(
    "seconds,expected",
    [(0, "0:00:00.00"), (1.234, "0:00:01.23"), (61.5, "0:01:01.50"), (3725.999, "1:02:06.00"), (-1, "0:00:00.00")],
)
def test_format_time(seconds, expected):
    assert format_time(seconds) == expected


def test_hex_to_ass_is_bgr_with_alpha():
    assert hex_to_ass("#FFE400") == "&H0000E4FF"
    assert hex_to_ass("#112233", alpha=0x80) == "&H80332211"


def test_escape_text_neutralises_override_tags():
    assert escape_text("{\\b1}hi") == "(/b1)hi"


def test_build_pages_respects_line_and_page_limits():
    words = make_words("das ist ein ziemlich langer Satz mit sehr vielen einzelnen Wörtern drin", step=0.3)
    pages = build_pages(words, max_chars=16, max_lines=2, pause_break=1.0)
    for page in pages:
        assert 1 <= len(page.lines) <= 2
        for line in page.lines:
            assert len(" ".join(w.text for w in line)) <= 16
    assert [w.text for p in pages for w in p.words] == [w.text for w in words]


def test_build_pages_breaks_on_sentence_end_and_pause():
    words = make_words("Hallo. Wie geht", step=0.3)
    words += make_words("es dir", start=words[-1].end + 2.0, step=0.3)
    pages = build_pages(words, max_chars=40, max_lines=2, pause_break=0.6)
    assert [[w.text for w in p.words] for p in pages] == [["Hallo."], ["Wie", "geht"], ["es", "dir"]]


def test_long_single_word_gets_own_line():
    words = make_words("Donaudampfschifffahrtsgesellschaft ist lang", step=0.3)
    pages = build_pages(words, max_chars=10, max_lines=2, pause_break=1.0)
    assert pages[0].lines[0][0].text.startswith("Donau")
    assert len(pages[0].lines[0]) == 1


def test_render_ass_has_one_event_per_word_with_highlight():
    cfg = SubtitleConfig(max_chars_per_line=20, max_lines=2, highlight_color="#FFE400", highlight_scale=100)
    words = make_words("eins zwei drei", step=0.5)
    ass = render_ass(words, cfg, 1080, 1920)
    events = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
    assert len(events) == 3
    assert "{\\1c&H0000E4FF}eins{\\r} zwei drei" in events[0]
    assert "eins {\\1c&H0000E4FF}zwei{\\r} drei" in events[1]
    assert "PlayResX: 1080" in ass and "PlayResY: 1920" in ass


def test_render_ass_events_are_contiguous_and_end_after_last_word():
    cfg = SubtitleConfig()
    words = make_words("a b c d", step=0.5)
    events = [line.split(",") for line in render_ass(words, cfg).splitlines() if line.startswith("Dialogue:")]
    for prev, nxt in zip(events, events[1:]):
        assert prev[2] == nxt[1]  # Ende == Start des nächsten
    assert events[-1][2] >= format_time(words[-1].end)


def test_render_ass_multiline_uses_hard_breaks_and_uppercase():
    cfg = SubtitleConfig(max_chars_per_line=8, max_lines=2, uppercase=True)
    ass = render_ass(make_words("eins zwei drei vier"), cfg)
    first = next(line for line in ass.splitlines() if line.startswith("Dialogue:"))
    assert "\\N" in first
    assert "ZWEI" in first


def test_style_uses_config_values():
    cfg = SubtitleConfig(font="Montserrat", font_size=90, margin_v=500, outline=5)
    style = next(line for line in render_ass([], cfg).splitlines() if line.startswith("Style:"))
    assert style.startswith("Style: Default,Montserrat,90,")
    assert style.endswith(",500,1")
    assert ",5,2,2," in style  # Outline, Shadow, Alignment (unten mittig)


def test_clip_words_shifts_to_clip_start():
    t = Transcript(language="de", duration=30, segments=[make_segment("vor dem clip", 0), make_segment("im clip", 10)])
    words = clip_words(t, 9.5, 12.0)
    assert [w.text for w in words] == ["im", "clip"]
    assert words[0].start == pytest.approx(0.5)


# --------------------------------------------------------------------------- Hook-Titel

from ytclips.config import HookTitleConfig  # noqa: E402
from ytclips.subtitles import clean_title, hook_event, wrap_title  # noqa: E402


def test_wrap_title_balances_lines():
    lines = wrap_title("Warum 90 Prozent aller Gründer im ersten Jahr scheitern", 22, 3)
    assert len(lines) == 3
    assert all(len(line) <= 22 for line in lines)
    assert " ".join(lines) == "Warum 90 Prozent aller Gründer im ersten Jahr scheitern"


def test_wrap_title_short_text_stays_one_line():
    assert wrap_title("Der größte Fehler", 22, 3) == ["Der größte Fehler"]


def test_wrap_title_respects_max_lines_even_if_lines_get_long():
    lines = wrap_title("eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf", 10, 2)
    assert len(lines) == 2


def test_clean_title_removes_emojis_and_outer_quotes():
    assert clean_title('„Das ändert alles 🔥🚀"') == "Das ändert alles"


def test_render_ass_with_title_adds_hook_style_and_event():
    ass = render_ass(make_words("eins zwei"), SubtitleConfig(), 1080, 1920, duration=30,
                     title="Der größte Fehler beim Lernen", hook=HookTitleConfig())
    styles = [line for line in ass.splitlines() if line.startswith("Style:")]
    assert styles[0].startswith("Style: Default,") and styles[1].startswith("Style: Hook,")
    assert ",3,16,0,8," in styles[1]  # Box, Innenabstand, kein Schatten, oben mittig
    assert styles[1].endswith(",90,90,290,1")  # Safe-Zone-Ränder
    hook = next(line for line in ass.splitlines() if ",Hook," in line and line.startswith("Dialogue:"))
    assert hook.startswith("Dialogue: 1,0:00:00.00,0:00:05.00,Hook,")
    assert "\\fad(150,300)" in hook and "\\N" in hook


def test_hook_is_clamped_to_clip_duration_and_can_be_disabled():
    event = hook_event("Titel", HookTitleConfig(duration=5), duration=3.2)
    assert ",0:00:03.20,Hook," in event
    ass = render_ass([], SubtitleConfig(), title="Titel", hook=HookTitleConfig(enabled=False))
    assert "Hook" not in ass
    assert "Hook" not in render_ass([], SubtitleConfig(), title="", hook=HookTitleConfig())


def test_overlong_hook_line_is_scaled_down():
    event = hook_event("Donaudampfschifffahrtsgesellschaftskapitänsmütze", HookTitleConfig())
    assert "\\fscx" in event


from ytclips.hookcard import split_emoji  # noqa: E402
from ytclips.subtitles import punctuate_title  # noqa: E402


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Ist Vibe Coding echtes Programmieren", "Ist Vibe Coding echtes Programmieren?"),
        ("Warum KI-Flyer niemand mehr lesen kann 🤯", "Warum KI-Flyer niemand mehr lesen kann? 🤯"),
        ("Die KI hat mich angelogen 😳🤖", "Die KI hat mich angelogen! 😳🤖"),
        ("Handwerk wird bald irrelevant.", "Handwerk wird bald irrelevant!"),
        ("Why nobody reads AI flyers", "Why nobody reads AI flyers?"),
        ("Schon fertig?! 🔥", "Schon fertig?! 🔥"),
        ("Der größte Fehler beim …", "Der größte Fehler beim …"),
        ("Wahnsinn!", "Wahnsinn!"),
    ],
)
def test_punctuate_title(title, expected):
    assert punctuate_title(title) == expected


def test_clean_title_can_keep_emojis():
    assert clean_title('„Das ändert alles 🔥"', keep_emoji=True) == "Das ändert alles 🔥"


def test_split_emoji_keeps_zwj_sequences_together():
    assert split_emoji("KI 👩‍💻 ist da 🇩🇪!") == [("KI ", False), ("👩‍💻", True), (" ist da ", False),
                                                  ("🇩🇪", True), ("!", False)]


def test_hook_event_adds_punctuation():
    assert "Ist das echt?" in hook_event("Ist das echt", HookTitleConfig())
