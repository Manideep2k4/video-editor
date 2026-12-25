import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import build_target
from improvements import binary_target, smooth, zscore


def test_build_target_maps_clip_ids_to_mean_scores():
    # duration 10s => 5 clips
    target = build_target(
        duration=10,
        relevant_clip_ids=[1, 3],
        saliency_scores=[[1.0, 2.0, 3.0], [0.0, 4.0, 2.0]],
    )
    assert target.shape == (5,)
    assert np.allclose(target, [0.0, 2.0, 0.0, 2.0, 0.0])


def test_build_target_ignores_out_of_range_and_empty():
    target = build_target(duration=6, relevant_clip_ids=[-1, 2, 9], saliency_scores=[[4, 4, 4], [1, 2, 3], [4, 4, 4]])
    assert np.allclose(target, [0.0, 0.0, 2.0])


def test_prediction_format_shape():
    # mimics evaluator-required keys
    pred = {
        "qid": 1,
        "query": "q",
        "vid": "v_0.0_10.0",
        "pred_relevant_windows": [[0.0, 10.0, 1.0]],
        "pred_saliency_scores": [0.1, 0.2, 0.3, 0.4, 0.5],
    }
    line = json.dumps(pred)
    obj = json.loads(line)
    assert obj["qid"] == 1
    assert len(obj["pred_saliency_scores"]) == 5
    assert len(obj["pred_relevant_windows"][0]) == 3


def test_binary_target_uses_any_annotator_at_least_4():
    # evaluator checks (each annotator score >= 4); positive if any annotator >= 4
    y = binary_target({
        "duration": 10,
        "relevant_clip_ids": [0, 1, 2],
        "saliency_scores": [[4, 2, 1], [3, 4, 0], [3, 3, 3]],
    })
    assert np.allclose(y, [1.0, 1.0, 0.0, 0.0, 0.0])


def test_smooth_same_length_and_zscore():
    s = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    assert np.allclose(smooth(s, 1), s)
    assert np.allclose(smooth(s, 3), [1 / 3, 1.0, 5 / 3])
    assert np.allclose(zscore(np.array([1.0, 2.0, 3.0])).mean(), 0.0, atol=1e-6)
