from hishells_pv.experimental.reconstruction.stress_test import score_groups


def test_exact_recovery_ignores_order():
    scores = score_groups([{"c", "d"}, {"b", "a"}], [{"a", "b"}, {"c", "d"}])
    assert scores["exact_scene"]
    assert scores["exact_groups"] == 2
    assert scores["fragmented_groups"] == scores["mixed_predictions"] == 0


def test_fragmentation_and_false_merge_are_distinguished():
    split = score_groups([{"a", "b"}, {"c", "d"}], [{"a", "b", "c", "d"}])
    assert not split["exact_scene"]
    assert split["fragmented_groups"] == 1
    assert split["mixed_predictions"] == 0
    merge = score_groups([{"a", "b", "c", "d"}], [{"a", "b"}, {"c", "d"}])
    assert merge["fragmented_groups"] == 0
    assert merge["mixed_predictions"] == 1


def test_null_scenes_and_missed_groups_are_not_confused():
    assert score_groups([], [])["exact_scene"]
    assert score_groups([{"noise"}], [])["false_only_predictions"] == 1
    missed = score_groups([], [{"a"}])
    assert not missed["exact_scene"]
    assert missed["exact_groups"] == 0
