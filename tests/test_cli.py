# -*- coding: utf-8 -*-
"""A4 CLI：进程内跑 check/hold/diff/report，看退出码、哨兵与证据 JSON。"""
import json

import pytest

import synth
from shot_metrics.cli import main


@pytest.fixture(scope="module")
def main_jsonl(tmp_path_factory):
    return synth.make_main(tmp_path_factory.mktemp("cli") / "main.jsonl")


def test_check_pass_and_sentinel(main_jsonl, tmp_path, capsys):
    out = tmp_path / "gate9_precond.json"
    code = main(["check", str(main_jsonl), "--out", str(out)])
    assert code == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["verdict"] == "PASS"
    assert doc["frac_8joint_valid"] >= 0.95 and doc["frac_inbox"] >= 0.95
    assert doc["n_frames_with_person"] >= 30
    assert "SHOT_METRICS_DONE cmd=check result=PASS" in capsys.readouterr().out


def test_check_garbage_v_fails(tmp_path, capsys):
    p = synth.make_garbage_v(tmp_path / "garbage.jsonl")
    code = main(["check", str(p), "--out", str(tmp_path / "g.json")])
    assert code == 1                                          # FAIL → 退出码 1
    doc = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
    assert doc["verdict"] == "FAIL"
    assert doc["frac_8joint_valid"] < 0.95
    assert "result=FAIL" in capsys.readouterr().out


def test_hold_pass(main_jsonl, tmp_path):
    out = tmp_path / "gate9b_hold.json"
    code = main(["hold", str(main_jsonl), "--out", str(out)])
    assert code == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["verdict"] == "PASS"
    assert doc["metrics"]["knee_dip_deg"]["n"] >= 20
    assert doc["metrics"]["knee_dip_deg"]["sd"] <= doc["metrics"]["knee_dip_deg"]["sigma_target"]


def test_diff_smoke(tmp_path):
    # 两次"完全相同"的 hold：Δ=0 < 3×sd(≈0 浮点噪声) → 判不可分辨 FAIL（诚实体裁）
    a = synth.make_standing(tmp_path / "a.jsonl")
    b = synth.make_standing(tmp_path / "b.jsonl")
    hold = tmp_path / "hold.json"
    main(["hold", str(a), "--out", str(hold)])
    code = main(["diff", str(a), str(b), "--sd-json", str(hold), "--out", str(tmp_path / "d.json")])
    assert code == 1
    doc = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    assert doc["verdict"] == "FAIL"
    assert doc["n_evaluated"] == 6
    assert doc["metrics"]["knee_dip_deg"]["ok"] is False      # sd(≈5.7e-14) > Δ(=0)


def test_report_three_shots(main_jsonl, tmp_path, capsys):
    out = tmp_path / "rep"
    code = main(["report", str(main_jsonl), "--out", str(out)])
    assert code == 0
    doc = json.loads((out / "session.json").read_text(encoding="utf-8"))
    acc = [p for p in doc["per_shot"] if p["accepted"]]
    assert len(acc) == 3
    assert doc["summary"]["n_accepted"] == 3
    assert doc["summary"]["availability"] == pytest.approx(1.0)
    assert doc["stats"]["knee_dip_deg"]["mean"] is not None
    pngs = list(out.glob("shot*.png"))
    assert len(pngs) == 3                                     # 三联叠画
    assert "SHOT_METRICS_DONE cmd=report result=REPORT" in capsys.readouterr().out


def test_report_agreement_two_runs(main_jsonl, tmp_path):
    b = synth.make_main(tmp_path / "b.jsonl")                 # 同构第二次"重测"
    out = tmp_path / "rep2"
    code = main(["report", str(main_jsonl), str(b), "--out", str(out)])
    assert code == 0
    doc = json.loads((out / "session.json").read_text(encoding="utf-8"))
    ag = doc["agreement"]
    assert ag["n_shots_a"] == 3 and ag["n_shots_b"] == 3
    assert ag["metrics"]["knee_dip_deg"]["n_pairs"] == 3


def test_report_rec_selftest_non_crash(tmp_path, capsys):
    p = "out/rec_selftest.jsonl"
    out = tmp_path / "selftest"
    code = main(["report", p, "--out", str(out)])
    assert code == 0                                          # 不崩、有哨兵与证据
    doc = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert doc["summary"]["outcome"] in ("NO_MOTION", "OK")
    assert "result=REPORT" in capsys.readouterr().out


def test_error_sentinel(tmp_path, capsys):
    code = main(["report", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "x")])
    assert code == 2
    assert "result=ERROR" in capsys.readouterr().out
