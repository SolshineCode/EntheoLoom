import numpy as np

from stage import lookahead as la
from test_stage_reactmetrics import _song, SR


def test_kicks_are_found_at_their_time_with_grid_flags():
    kicks = [0.5 + 1.2 * k for k in range(5)]              # 100 BPM: a kick every second beat, from the downbeat at 0.5 s
    off = 3.35                                             # between beats and away from the others (past the refractory gap)
    s = la.schedule(_song(kicks=kicks + [off], dur=7.0), SR, 100.0, 0.5)
    t = s["kick"]["t"] + 0.5                               # back to file time
    for k in kicks + [off]:
        assert np.min(np.abs(t - k)) < 0.02, k
    i = int(np.argmin(np.abs(t - off)))
    assert not s["kick"]["grid"][i]
    j = int(np.argmin(np.abs(t - kicks[2])))
    assert s["kick"]["grid"][j] and s["kick"]["strength"][j] > s["kick"]["strength"][i]


def test_refractory_gap_keeps_one_hit_of_a_roll():
    roll = [1.0 + 0.04 * k for k in range(6)]               # a 40 ms roll is one gesture, not six hits
    s = la.schedule(_song(kicks=roll + [3.0], dur=4.0), SR, 120.0, 0.0)
    assert len(s["kick"]["t"]) <= 3


def test_quiet_passage_hits_scale_to_local_energy():
    x = _song(kicks=[0.5, 1.0, 1.5, 2.0, 3.5, 4.0, 4.5, 5.0], dur=6.0)
    x[int(2.9 * SR):] *= 0.1                                # the last second-and-a-half is ten times quieter
    s = la.schedule(x, SR, 120.0, 0.5)
    st = s["kick"]["strength"]
    assert len(st) >= 8 and st.min() > 0.25
    assert st[-3:].mean() > 0.4 * st[:3].mean()             # still a clear hit relative to ITS passage


def test_hats_found_and_no_hats_in_a_kick_only_song():
    hats = [0.7, 1.2, 2.0, 3.3, 4.1]
    s = la.schedule(_song(hats=hats, dur=5.0), SR, 120.0, 0.0)
    assert len(s["hat"]["t"]) == len(hats) and np.all(np.abs(s["hat"]["t"] - np.array(hats)) < 0.02)
    k = la.schedule(_song(kicks=[0.5, 1.0, 1.5, 2.0], dur=3.0), SR, 120.0, 0.5)
    assert len(k["hat"]["t"]) == 0
