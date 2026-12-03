# -*- coding: utf-8 -*-
"""replay 单元测试：dets_to_rows 纯函数、replay_files 去重/frames 契约（桩替身，无模型）、
真模型验收（默认产物或素材缺失时整组跳过）。"""
import json
from pathlib import Path

import numpy as np
import pytest

from shot_metrics.replay import (DEFAULT_ONNX, DEFAULT_PARAMS, DEFAULT_TABLE,
                                 dets_to_rows, replay_files)

ROOT = Path(__file__).resolve().parents[1]


def _fake_det(conf, box, kpt0):
    kpts = np.zeros((17, 3), np.float32)
    kpts[0] = kpt0
    return dict(box=list(box), conf=conf, cls=1, kpts=kpts)


def test_dets_to_rows_layout_rounding_order():
    dets = [
        _fake_det(0.31234, [10.04, 20.0, 110.49, 220.0], [1.234, 2.345, 0.987]),
        _fake_det(0.9, [100.0, 50.0, 300.0, 400.0], [10.0, 20.0, 0.5]),
    ]
    rows = dets_to_rows(dets)
    assert len(rows) == 2
    r0 = rows[0]                                   # conf 降序：0.9 在前
    assert len(r0) == 57
    assert r0[:6] == [100.0, 50.0, 300.0, 400.0, 0.9, 0]   # cls 槽恒 0（板端口径）
    assert r0[6:9] == [10.0, 20.0, 0.5]
    assert r0[8::3] == [round(0.5, 2)] + [0.0] * 16        # v 槽在 8, 11, ..., 56
    r1 = rows[1]
    assert r1[:4] == [10.0, 20.0, 110.5, 220.0]            # xy 0.1 px
    assert r1[4] == 0.312                                  # conf 0.001
    assert r1[6:9] == [1.2, 2.3, 0.99]                     # kx/ky 0.1、v 0.02


class _StubReplayer:
    """替身：记录 run_frame 调用，回最小 schema dict（replay_files 逻辑测试用，不碰模型）。"""

    def __init__(self):
        self.calls = []

    def run_frame(self, img320, conf=0.25, iou=0.45, seq=None, src=""):
        self.calls.append((seq, src, img320.shape))
        return dict(boxes=[[0.0] * 57], ms={"cap": 1.0}, dev="sim-replay",
                    _seq=seq, _src=src), 12.3


def test_replay_files_dedup_sort_frames_contract(tmp_path):
    x = (np.arange(320 * 320 * 3, dtype=np.uint8) * 3 + 1).tobytes()
    y = (np.arange(320 * 320 * 3, dtype=np.uint8) * 7 + 5).tobytes()
    d = tmp_path / "src"
    d.mkdir()
    (d / "b.rgb").write_bytes(x)        # 与 a.rgb 同内容 → 去重，保名字靠前的 a
    (d / "a.rgb").write_bytes(x)
    (d / "c.rgb").write_bytes(y)
    fd = tmp_path / "frames"
    out = tmp_path / "r.jsonl"
    stub = _StubReplayer()
    s = replay_files([d / "b.rgb", d / "a.rgb", d / "c.rgb"], out, frames_dir=fd, replayer=stub)

    assert s == dict(n_input=3, n_unique=2, n_person_frames=2, sim_ms_median=12.3)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and len(set(lines)) == 2            # 无重复行
    objs = [json.loads(ln) for ln in lines]
    assert [o["_seq"] for o in objs] == [0, 1]                 # 唯一帧序号从 0
    assert [o["_src"] for o in objs] == ["a.rgb", "c.rgb"]     # 排序序 + md5 保留首份
    assert stub.calls[0][:2] == (0, "a.rgb")
    assert sorted(p.name for p in fd.iterdir()) == ["u000000.rgb", "u000001.rgb"]
    assert (fd / "u000000.rgb").read_bytes() == x              # u%06d.rgb = 原模型输入字节
    assert (fd / "u000001.rgb").read_bytes() == y


def test_replay_files_limit_stops_after_n_unique(tmp_path):
    y = (np.arange(320 * 320 * 3, dtype=np.uint8) * 7 + 5).tobytes()
    d = tmp_path / "src"
    d.mkdir()
    (d / "a.rgb").write_bytes(y)
    (d / "b.rgb").write_bytes(y)        # 重复帧
    (d / "c.rgb").write_bytes(y + b"\x00")   # .rgb 尺寸不对也不会被读到（limit 先裁）
    stub = _StubReplayer()
    s = replay_files([d / p for p in ("a.rgb", "b.rgb", "c.rgb")], tmp_path / "r.jsonl",
                     replayer=stub, limit=1)
    assert s["n_input"] == 3 and s["n_unique"] == 1
    assert len(stub.calls) == 1


_NEED = [ROOT / DEFAULT_TABLE, ROOT / DEFAULT_PARAMS, ROOT / DEFAULT_ONNX,
         ROOT / "build/pose_tail.onnx", ROOT / "build/probe.yuyv"]
_MISSING = [str(p) for p in _NEED if not p.exists()]


@pytest.mark.skipif(bool(_MISSING), reason="缺默认产物/素材: " + ", ".join(_MISSING))
def test_probe_yuyv_board_acceptance():
    """真模型验收（今日只读探针实测：conf≈0.58、box≈[288,122,397,364]、v_max≥0.95）。"""
    from shot_metrics.preprocess import rgb320_from_file
    from shot_metrics.replay import Replayer

    img320 = rgb320_from_file(ROOT / "build/probe.yuyv")
    rp = Replayer(table=str(ROOT / DEFAULT_TABLE), params=str(ROOT / DEFAULT_PARAMS),
                  onnx=str(ROOT / DEFAULT_ONNX), tail_out=str(ROOT / "build/pose_tail.onnx"))
    obj, sim_ms = rp.run_frame(img320, 0.25, 0.45, seq=0, src="probe.yuyv")

    assert obj["dev"] == "sim-replay" and obj["pose"] is True and obj["cam_ok"] is True
    assert (obj["w"], obj["h"], obj["src_w"], obj["src_h"]) == (320, 320, 640, 480)
    assert obj["conf"] == 0.25 and obj["iou"] == 0.45
    assert obj["_seq"] == 0 and obj["_src"] == "probe.yuyv"
    assert obj["ms"]["cap"] == sim_ms > 0.0
    assert obj["ms"]["infer"] == 0.0 and obj["ms"]["tail"] == 0.0

    rows = obj["boxes"]
    assert rows, "probe.yuyv 应至少检出一个人"
    top = rows[0]                                   # conf 降序第一人
    assert abs(top[4] - 0.58) <= 0.02
    for got, want in zip(top[:4], (288.0, 122.0, 397.0, 364.0)):
        assert abs(got - want) <= 2.0
    assert max(top[8::3]) >= 0.95                   # 关键点可见性最大值
