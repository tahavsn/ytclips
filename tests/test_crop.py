from ytclips.crop import CropPlan, center_plan, crop_size, fill_gaps, smooth_track


def test_crop_size_landscape_and_portrait():
    assert crop_size(1920, 1080) == (606, 1080)
    assert crop_size(1080, 1920) == (1080, 1920)
    assert crop_size(1000, 1000) == (562, 1000)


def test_center_plan_expression_is_constant():
    plan = center_plan(1920, 1080)
    assert plan.x_expr() == str((1920 - 606) // 2)
    assert plan.filter().startswith("crop=606:1080:")


def test_fill_gaps():
    assert fill_gaps([(0, None), (1, 10.0), (2, None)]) == [(0, 10.0), (1, 10.0), (2, 10.0)]
    assert fill_gaps([(0, None)]) is None


def test_smooth_track_ignores_jitter():
    samples = [(i * 0.25, 960 + (15 if i % 2 else -15)) for i in range(40)]
    kf = smooth_track(samples, 1920, 606, deadzone=0.08)
    assert len(kf) == 1
    assert abs(kf[0][1] - (960 - 303)) <= 15


def test_smooth_track_follows_sustained_move_and_clamps():
    samples = [(i * 0.25, 600.0) for i in range(20)] + [(5 + i * 0.25, 1900.0) for i in range(20)]
    kf = smooth_track(samples, 1920, 606, deadzone=0.08)
    xs = [x for _, x in kf]
    assert xs[0] == 297.0
    assert xs[-1] == 1920 - 606  # am rechten Rand begrenzt
    assert all(b[0] > a[0] for a, b in zip(kf, kf[1:]))


def test_large_jump_becomes_hard_cut_at_first_detection():
    samples = [(i * 0.25, 400.0) for i in range(20)] + [(5 + i * 0.25, 1500.0) for i in range(20)]
    kf = smooth_track(samples, 1920, 606)
    (t_a, x_a), (t_b, x_b) = kf[-2], kf[-1]
    assert t_a == 5.0  # erster Sample nach dem Sprung, nicht verzögert
    assert t_b - t_a < 0.01
    assert x_a != x_b


def test_small_move_is_smooth_pan():
    samples = [(i * 0.25, 900.0) for i in range(20)] + [(5 + i * 0.25, 1150.0) for i in range(20)]
    kf = smooth_track(samples, 1920, 606)
    assert kf[-1][0] - kf[-2][0] > 0.3


def test_single_outlier_does_not_move_camera():
    samples = [(i * 0.25, 960.0) for i in range(20)]
    samples[10] = (2.5, 100.0)
    assert len(smooth_track(samples, 1920, 606)) == 1


def test_x_expr_piecewise_linear():
    plan = CropPlan(1920, 1080, 606, 1080, 0, [(0.0, 100.0), (2.0, 100.0), (2.5, 500.0)], "face")
    expr = plan.x_expr()
    assert expr.startswith("if(lt(t,2.000),100.0,if(lt(t,2.500),100.0+(400.0)*(t-2.000)/0.500,500.0))")


# --------------------------------------------------------------------------- Sprechererkennung

import math  # noqa: E402

from ytclips.crop import (  # noqa: E402
    FaceObs,
    _tiles,
    assign_tracks,
    choose_speaker,
    merge_detections,
    follow_voices,
    map_voices,
    mouth_activity,
    phrase_starts,
    speech_scores,
    stitch_tracks,
)

FPS = 8


def talking(i: int) -> float:
    """Mundöffnung eines Sprechenden: schwankt deutlich von Sample zu Sample."""
    return 0.15 + 0.1 * math.sin(i * 1.7)


def make_frames(seconds: float, people: dict[float, object]) -> list:
    """people: x-Mitte -> Funktion(i, t) -> Mundöffnung (None = Profil/keine Landmarks)."""
    frames = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        frames.append((t, [FaceObs(cx=x, cy=400, size=80, mouth=fn(i, t)) for x, fn in people.items()]))
    return frames


def silent(i, t):
    return 0.05


def test_merge_detections_removes_tile_duplicates():
    faces = [FaceObs(100, 100, 80), FaceObs(105, 98, 70), FaceObs(600, 100, 80)]
    assert [f.cx for f in merge_detections(faces)] == [100, 600]


def test_assign_tracks_keeps_ids_and_starts_new_after_jump():
    frames = [(0.0, [FaceObs(100, 100, 80), FaceObs(900, 100, 80)]),
              (0.125, [FaceObs(910, 100, 80), FaceObs(104, 100, 80)]),
              (0.25, [FaceObs(1500, 100, 80)])]
    assert assign_tracks(frames) == 3
    assert frames[1][1][1].track == frames[0][1][0].track
    assert frames[1][1][0].track == frames[0][1][1].track
    assert frames[2][1][0].track == 2


def test_mouth_activity_is_higher_for_speaker():
    frames = make_frames(3, {300: lambda i, t: talking(i), 1500: silent})
    assign_tracks(frames)
    act = mouth_activity(frames)[12]
    assert act[0] > 10 * act[1]


def test_choose_speaker_follows_the_talking_person_and_cuts():
    # 0–4 s spricht links, danach rechts
    frames = make_frames(8, {
        300: lambda i, t: talking(i) if t < 4 else 0.05,
        1500: lambda i, t: talking(i) if t >= 4 else 0.05,
    })
    assign_tracks(frames)
    samples, cuts = choose_speaker(frames)
    assert samples[8][1] == 300
    assert samples[-1][1] == 1500
    assert len(cuts) == 1 and 3.5 <= next(iter(cuts)) <= 4.5


def test_short_interjection_does_not_cause_a_cut():
    frames = make_frames(6, {
        300: lambda i, t: talking(i) if not 3 <= t < 3.4 else 0.05,
        1500: lambda i, t: talking(i) if 3 <= t < 3.4 else 0.05,
    })
    assign_tracks(frames)
    samples, cuts = choose_speaker(frames)
    assert not cuts and {x for _, x in samples} == {300}


def test_current_speaker_in_profile_keeps_the_camera():
    # Links spricht, dreht sich ab 2 s ins Profil (keine Landmarks); rechts zappelt leicht
    frames = make_frames(6, {
        300: lambda i, t: talking(i) if t < 2 else None,
        1500: lambda i, t: 0.05 + 0.03 * (i % 2),
    })
    assign_tracks(frames)
    samples, cuts = choose_speaker(frames)
    assert not cuts and samples[-1][1] == 300


def test_lip_movement_outside_speech_is_ignored():
    frames = make_frames(6, {
        300: lambda i, t: talking(i) if t < 2 else 0.05,
        1500: lambda i, t: talking(i) if t >= 2 else 0.05,  # kaut nur, niemand spricht
    })
    assign_tracks(frames)
    samples, cuts = choose_speaker(frames, speech=[(0.0, 2.0)])
    assert not cuts and samples[-1][1] == 300


def test_cut_in_smooth_track_is_immediate():
    samples = [(i / FPS, 300.0 if i < 32 else 1000.0) for i in range(64)]
    kf = smooth_track(samples, 1920, 606, cuts={4.0})
    (t_a, x_a), (t_b, x_b) = kf[-2], kf[-1]
    assert t_a == 4.0 and t_b - t_a < 0.01 and x_a != x_b


def test_tiles_only_for_landscape():
    assert _tiles(1080, 1920) == [(0, 0, 1080, 1920)]
    regions = _tiles(1920, 1080)
    assert regions[0] == (0, 0, 1920, 1080) and len(regions) > 4
    assert all(x + w <= 1920 and y + h <= 1080 for x, y, w, h in regions)


def test_laughing_listener_with_open_mouth_does_not_steal_the_camera():
    # Rechts lacht jemand mit weit offenem Mund – absolut bewegen sich seine Lippen doppelt
    # so stark wie die des Sprechers links. Relativ zur Ruheöffnung spricht aber links.
    frames = make_frames(6, {
        300: lambda i, t: 0.05 + 0.05 * math.sin(i * 1.7),
        1500: lambda i, t: 0.35 + 0.12 * math.sin(i * 1.3),
    })
    assign_tracks(frames)
    raw = mouth_activity(frames)[20]
    assert raw[1] > 1.5 * raw[0]
    samples, cuts = choose_speaker(frames)
    assert not cuts and {x for _, x in samples} == {300}


def test_after_camera_cut_the_talking_face_wins_over_a_big_unmeasurable_one():
    # Nach einem Schnitt: großes Gesicht im Profil (keine Lippen messbar) und ein kleineres,
    # das erst kurz nach dem Schnitt zu sprechen beginnt. Die Kamera nimmt das sprechende –
    # und bleibt nicht am großen hängen, nur weil im Moment des Schnitts niemand sprach.
    frames = make_frames(2, {300: lambda i, t: talking(i)})
    for i in range(16, 64):
        t = i / FPS
        frames.append((t, [FaceObs(cx=1700, cy=400, size=160, mouth=None),
                           FaceObs(cx=900, cy=400, size=80, mouth=talking(i) if t >= 3.5 else 0.05)]))
    assign_tracks(frames)
    samples, _ = choose_speaker(frames)
    assert {x for t, x in samples if t >= 2.6} == {900}


def test_phrase_starts_split_at_pauses_and_sentence_ends():
    words = [(0.0, 0.3, "Ja,"), (0.35, 0.6, "genau."), (0.65, 0.9, "Bei"), (0.95, 1.2, "Google"),
             (1.8, 2.0, "Und"), (2.05, 2.3, "dann")]
    assert phrase_starts(words) == [0.0, 0.65, 1.8]


def test_speaker_cut_is_moved_back_to_the_start_of_the_phrase():
    # Rechts beginnt bei 4 s zu sprechen, ist aber bis 5.5 s im Profil (keine Lippen messbar)
    # – wie ein stiller Zuhörer, der immer im Profil sitzt. Die Messung erkennt ihn erst
    # spät; der Schnitt soll trotzdem bei 4 s liegen.
    frames = make_frames(10, {
        300: lambda i, t: talking(i) if t < 3.8 else 0.05,
        1500: lambda i, t: None if 4 <= t < 5.5 else (talking(i) if t >= 4 else 0.05),
        1800: lambda i, t: None,
    })
    assign_tracks(frames)
    speech = [(0.0, 3.8), (4.0, 10.0)]
    _, late = choose_speaker(frames, speech)
    samples, cuts = choose_speaker(frames, speech, phrases=[0.0, 4.0])
    assert min(late) > 5.0
    assert len(cuts) == 1 and 4.0 <= next(iter(cuts)) <= 4.2
    assert {x for t, x in samples if t >= 4.2} == {1500}


def test_cut_is_not_moved_back_over_the_previous_speaker():
    # Ohne Pause zwischen den Sprechern liegt der Äußerungsbeginn noch beim alten Sprecher –
    # dann nur bis zu dessen letztem nachweisbaren Wort zurück.
    frames = make_frames(10, {
        300: lambda i, t: talking(i) if t < 5 else 0.05,
        1500: lambda i, t: talking(i) if t >= 5 else 0.05,
    })
    assign_tracks(frames)
    samples, cuts = choose_speaker(frames, [(0.0, 10.0)], phrases=[0.0, 3.0])
    assert len(cuts) == 1 and next(iter(cuts)) >= 4.5
    assert {x for t, x in samples if t < 4.5} == {300}


# --------------------------------------------------------------------------- Stimme -> Gesicht


def laughing(i: int) -> float:
    """Lachen: weit offener Mund, der sich stark bewegt."""
    return 0.35 + 0.12 * math.sin(i * 1.3)


def voice_plan(frames, turns):
    assign_tracks(frames)
    activity = mouth_activity(frames)
    mapping = map_voices(frames, turns, activity, speech_scores(frames, activity))
    return mapping


def test_stitch_tracks_joins_fragments_of_the_same_person():
    frames = make_frames(4, {300: silent, 1500: silent})
    for t, faces in frames:
        if t >= 2:  # Person links lehnt sich vor -> Detektor liefert eine versetzte Box
            faces[0].cx = 360
    # Übergang mit Doppel-Erkennung (alte und neue Box gleichzeitig)
    frames[16][1].append(FaceObs(cx=300, cy=400, size=80))
    assign_tracks(frames)
    assert len({f.track for _, faces in frames for f in faces if f.cx < 1000}) == 2
    stitch_tracks(frames)
    ids = {f.track for _, faces in frames for f in faces if f.cx < 1000}
    assert len(ids) == 1
    assert all(sum(f.cx < 1000 for f in faces) == 1 for _, faces in frames)


def test_voice_is_mapped_to_the_face_whose_lips_lead():
    # Stimme 0 (0–5 s) gehört links, Stimme 1 (5–10 s) rechts
    frames = make_frames(10, {
        300: lambda i, t: talking(i) if t < 5 else 0.05,
        1500: lambda i, t: talking(i) if t >= 5 else 0.05,
    })
    mapping = voice_plan(frames, [(0.0, 5.0, 0), (5.0, 10.0, 1)])
    left = frames[0][1][0].track
    right = frames[0][1][1].track
    assert mapping == {0: [left], 1: [right]}


def test_laughing_listener_does_not_get_the_voice_of_a_speaker_in_profile():
    # Rechts spricht im Profil (keine Lippen messbar), links lacht die ganze Zeit
    frames = make_frames(10, {300: lambda i, t: laughing(i) if 3 <= t < 6 else 0.05, 1500: lambda i, t: None})
    mapping = voice_plan(frames, [(0.0, 10.0, 0)])
    assert mapping == {0: [frames[0][1][1].track]}


def test_camera_follows_the_voice_and_cuts_at_the_turn_start():
    frames = make_frames(10, {
        300: lambda i, t: talking(i) if t < 5 else 0.05,
        1500: lambda i, t: talking(i) if t >= 5 else 0.05,
    })
    assign_tracks(frames)
    samples, cuts = choose_speaker(frames, [(0.0, 4.9), (5.0, 10.0)], turns=[(0.0, 4.9, 0), (5.0, 10.0, 1)])
    assert cuts == {5.0}
    assert {x for t, x in samples if t < 5} == {300} and {x for t, x in samples if t >= 5} == {1500}


def test_camera_holds_on_speaker_hidden_by_an_overlay():
    # Links spricht; 3–7 s verdeckt eine Einblendung sein Gesicht, rechts zuckt kurz
    frames = make_frames(10, {300: lambda i, t: talking(i), 1500: silent})
    for t, faces in frames:
        if 3 <= t < 7:
            faces.pop(0)
    assign_tracks(frames)
    mapping = {0: [frames[0][1][0].track]}
    # Zweites Bruchstück desselben Gesichts nach der Einblendung
    after = {f.track for t, faces in frames if t >= 7 for f in faces if f.cx < 1000}
    mapping[0] += sorted(after - set(mapping[0]))
    right = frames[0][1][1].track
    chosen, cuts = follow_voices(frames, [(0.0, 10.0, 0)], mapping, [right] * len(frames))
    assert right not in chosen and not cuts
