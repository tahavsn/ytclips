import numpy as np

from ytclips import voice


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_fbank_shape_and_mean_normalisation():
    x = np.random.default_rng(0).normal(size=voice.SAMPLE_RATE).astype(np.float32) * 1000
    f = voice.fbank(x)
    assert f.shape == (98, 80)
    assert np.allclose(f.mean(axis=0), 0, atol=1e-4)
    assert voice.fbank(x[:100]) is None


def test_cluster_separates_two_voices():
    rng = np.random.default_rng(1)
    a, b = np.eye(16)[0], np.eye(16)[1]
    emb = np.stack([_unit(a + 0.2 * rng.normal(size=16)) for _ in range(6)]
                   + [_unit(b + 0.2 * rng.normal(size=16)) for _ in range(6)])
    labels = voice.cluster(emb)
    assert len(set(labels[:6])) == 1 and len(set(labels[6:])) == 1 and labels[0] != labels[6]


def test_turns_follow_the_voice_and_absorb_short_interjections():
    rng = np.random.default_rng(2)
    a, b = np.eye(16)[0], np.eye(16)[1]  # zwei klar verschiedene Stimmen
    # Stimme A 0–10 s, B 10–20 s; Fenster alle 0,25 s
    starts = [i * voice.HOP for i in range(int((20 - voice.WINDOW) / voice.HOP) + 1)]
    emb = np.stack([_unit((a if s + voice.WINDOW / 2 < 10 else b) + 0.1 * rng.normal(size=16)) for s in starts])
    words = [(t, t + 0.4, "w") for t in np.arange(0, 19.5, 0.5)]
    turns = voice.turns_from_embeddings(starts, emb, words)
    assert len(turns) == 2 and turns[0][2] != turns[1][2]
    assert 9.0 <= turns[1][0] <= 10.5


def test_merge_short_turns():
    turns = [[0.0, 5.0, 0], [5.0, 5.4, 1], [5.4, 9.0, 0], [9.0, 15.0, 1]]
    assert voice._merge_short(turns) == [(0.0, 9.0, 0), (9.0, 15.0, 1)]
