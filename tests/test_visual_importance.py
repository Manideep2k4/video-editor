import pytest

np = pytest.importorskip("numpy")

from editor.edl import Edl, Source
from editor.index import visual_importance as vi
from editor.index.schema import MediaIndex, Segment
from editor.tools.builtin import SuggestReelParams, suggest_reel
from editor.tools.registry import ToolContext


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float32)

    def to(self, _dev):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeModel:
    def get_text_features(self, **_kwargs):
        return _FakeTensor([[1.0, 0.0, 0.0]])


class _FakeProcessor:
    def __call__(self, **_kwargs):
        return {"input_ids": _FakeTensor([1])}


def _fake_clip(monkeypatch):
    monkeypatch.setattr(vi, "_model_cache", {})
    monkeypatch.setattr(vi, "_warned", False)
    monkeypatch.setattr(vi, "load_clip_model", lambda device="auto": {
        "torch": type("T", (), {"no_grad": staticmethod(lambda: _NoGrad())}),
        "model": _FakeModel(), "processor": _FakeProcessor(), "device": "cpu",
    })


def test_smooth_scores_same_length_edge_padded():
    s = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    assert np.allclose(vi.smooth_scores(s, 1), s)
    assert np.allclose(vi.smooth_scores(s, 3), [1 / 3, 1.0, 5 / 3])


def test_score_query_cosine_and_smoothing(monkeypatch):
    _fake_clip(monkeypatch)
    emb = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]], dtype=np.float32)
    raw = vi.score_query(emb, "anything", k=1)
    assert np.allclose(raw, [1.0, 0.0, 1.0])
    sm = vi.score_query(emb, "anything", k=3)
    assert np.allclose(sm, [2 / 3, 2 / 3, 2 / 3])


def test_avg_ranks_and_fuse_highlights():
    assert np.allclose(vi.avg_ranks([1, 2, 3], [1, 3, 2]), [0.0, 0.75, 0.75])
    segs = [Segment(s=0, e=4, text="a", score=9.0), Segment(s=4, e=8, text="b", score=1.0)]
    # reversed visual ranks tie with reversed text ranks (average rank 1.5 each)
    tied = vi.fuse_highlights(segs, np.array([0.0, 0.0, 1.0, 1.0], np.float32))
    assert tied[0].score == tied[1].score == 5.0
    # aligned visual ranks reinforce the text ranking
    out = vi.fuse_highlights(segs, np.array([1.0, 1.0, 0.0, 0.0], np.float32))
    assert out[0].score > out[1].score
    assert segs[0].score == 9.0  # no in-place mutation


def test_sidecar_missing_falls_back_to_existing_highlights(tmp_path, monkeypatch):
    _fake_clip(monkeypatch)
    video = tmp_path / "talk.mp4"
    assert vi.load_sidecar(video) is None
    idx = MediaIndex(source_id="v1", duration_s=30, highlights=[
        Segment(s=0, e=10, text="first", score=2.0),
        Segment(s=10, e=20, text="second", score=9.0),
        Segment(s=20, e=30, text="third", score=3.0),
    ])
    edl = Edl(sources=[Source(id="v1", path=str(video), duration_s=30)], clips=[])
    ctx = ToolContext(edl=edl, indexes={"v1": idx}, intent="best joke")
    patch = suggest_reel(ctx, SuggestReelParams(min_s=8, max_s=15, rank=1))
    assert "10s to 20s" in patch.note
    assert [s.score for s in ctx.indexes["v1"].highlights] == [2.0, 9.0, 3.0]


def test_sidecar_changes_ranking_by_rank_fusion(tmp_path, monkeypatch):
    _fake_clip(monkeypatch)
    video = tmp_path / "talk.mp4"
    emb = np.array([[1, 0, 0]] * 7 + [[0, 1, 0]] * 8, dtype=np.float16)
    np.savez(video.with_name("talk.clip.npz"), features=emb)
    monkeypatch.setattr(vi, "load_clip_model", lambda device="auto": {
        "torch": type("T", (), {"no_grad": staticmethod(lambda: _NoGrad())}),
        "model": type("M", (), {"get_text_features": staticmethod(lambda **kw: _FakeTensor([[0, 1, 0]]))})(),
        "processor": _FakeProcessor(), "device": "cpu",
    })
    idx = MediaIndex(source_id="v1", duration_s=30, highlights=[
        Segment(s=0, e=10, text="first", score=9.0),
        Segment(s=10, e=20, text="second", score=1.0),
        Segment(s=20, e=30, text="third", score=5.0),
    ])
    edl = Edl(sources=[Source(id="v1", path=str(video), duration_s=30)], clips=[])
    params = SuggestReelParams(min_s=8, max_s=15, rank=1)
    patch = suggest_reel(ToolContext(edl=edl, indexes={"v1": idx}), params)
    assert "20s to 30s" in patch.note  # rank fusion overrides the highest existing score


def test_missing_model_warns_once_and_skips(tmp_path, monkeypatch, capsys):
    import builtins

    real_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(vi, "_model_cache", {})
    monkeypatch.setattr(vi, "_warned", False)
    monkeypatch.setattr(builtins, "__import__", no_torch)
    assert vi.embed_video_to_sidecar(tmp_path / "talk.mp4") is None
    assert vi.embed_video_to_sidecar(tmp_path / "talk.mp4") is None
    assert capsys.readouterr().err.count("warning: visual importance skipped") == 1
