import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import build_target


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
