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
    mouth_activity,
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
