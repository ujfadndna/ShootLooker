#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""门 9-P 评估：SPL 罚球动捕 → (P3) 指标参考带 + 一致性基准；(P4) 分段器 2.7fps 干跑。

对每个 trial：
  [真值 @原生fps] dip=髋最低帧；release=球-腕距离连续超阈（用球数据，板端做不到的真值）；
                  set=dip 与 release 间肘角最小帧；在真值事件上取 v1 指标。
  [干跑 @~2.7fps] 每 k=round(fps/2.7) 帧抽 1 帧 → segment_track → 检出率、事件时间误差(ms)。
  [阈值扫描] thr_dip_frac ∈ {0.04, 0.06, 0.08} 的检出率。
输出：build/instrument/gate9P_eval.json + 人类摘要。末行 SPL_EVAL_DONE。
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shot_metrics.spl_adapter import load_trial, hoop_axis, side_by_ball, _finite3  # noqa: E402
from shot_metrics.angles import (add_virtual, joint_series, mask_visibility,  # noqa: E402
                                 torso_series, trunk_lean_series, vertical_series)
from shot_metrics import events  # noqa: E402
from shot_metrics.segment import _rolling_base, segment_track  # noqa: E402

V1 = ["knee_dip_deg", "hip_dip_deg", "elbow_set_deg", "shoulder_set_deg",
      "trunk_lean_set_deg", "hip_drop_tl"]


def series_from_frames(kpts_stack, side):
    """kpts_stack: (T,17,3)=x,y,v（v 用作可见度）。"""
    kv3 = add_virtual(kpts_stack)
    kv = mask_visibility(kv3[:, :, :2], kv3[:, :, 2])
    return dict(knee=joint_series(kv, "knee", side), hip=joint_series(kv, "hip", side),
                elbow=joint_series(kv, "elbow", side),
                shoulder=joint_series(kv, "shoulder", side),
                lean=trunk_lean_series(kv), hip_y=vertical_series(kv, "mid_hip"),
                torso=torso_series(kv))


def dataset_hoop_axis(files):
    """聚合全部 trial 的球水平位移，多数投票定朝篮筐的轴与符号（整个数据集恒定）。"""
    votes = {"x+": 0, "x-": 0, "y+": 0, "y-": 0}
    for f in files:
        try:
            tr = load_trial(f)
            pts = [fr["data"]["ball"] for fr in tr["tracking"] if _finite3(fr["data"].get("ball"))]
            if len(pts) < 10:
                continue
            dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
            if abs(dx) < 1.0 and abs(dy) < 1.0:
                continue
            if abs(dx) >= abs(dy):
                votes["x+" if dx > 0 else "x-"] += 1
            else:
                votes["y+" if dy > 0 else "y-"] += 1
        except Exception:
            continue
    best = max(votes, key=votes.get)
    axis, s = best[0], (1 if best[1] == "+" else -1)
    return axis, s, votes


def eval_trial(path, axis=None, sign=None, thr_fracs=(0.08,)):
    """一个 trial → (metrics60 dict | None, dry dict | None, skip_reason)。"""
    trial = load_trial(path)
    sr = float(trial.get("sampling_rate", 30))
    tracking = trial["tracking"]
    if axis is None or sign is None:
        axis, sign = hoop_axis(tracking)
    ai = 0 if axis == "x" else 1
    side = side_by_ball(tracking, axis, sign) or "right"
    p = [f["data"].get("player", {}) for f in tracking]
    b = [f["data"].get("ball") for f in tracking]

    def pt(i, name):
        v = p[i].get(name)
        return np.array(v, float) if isinstance(v, (list, tuple)) and np.isfinite(v[0]) else None

    K = len(p)
    arr = np.full((K, 17, 3), np.nan)
    names = [nm for _, nm in (("nose", "NOSE"), ("left_eye", "LEFT_EYE"), ("right_eye", "RIGHT_EYE"),
                              ("left_ear", "LEFT_EAR"), ("right_ear", "RIGHT_EAR"),
                              ("left_shoulder", "LEFT_SHOULDER"), ("right_shoulder", "RIGHT_SHOULDER"),
                              ("left_elbow", "LEFT_ELBOW"), ("right_elbow", "RIGHT_ELBOW"),
                              ("left_wrist", "LEFT_WRIST"), ("right_wrist", "RIGHT_WRIST"),
                              ("left_hip", "LEFT_HIP"), ("right_hip", "RIGHT_HIP"),
                              ("left_knee", "LEFT_KNEE"), ("right_knee", "RIGHT_KNEE"),
                              ("left_ankle", "LEFT_ANKLE"), ("right_ankle", "RIGHT_ANKLE"))]
    for i in range(K):
        for j, nm in enumerate(names):
            v = p[i].get(nm)
            if _finite3(v):
                arr[i, j, 0] = v[ai] * sign          # 矢状面：朝篮筐方向
                arr[i, j, 1] = -v[2]                  # 竖直向下（图像习惯），膝/髋/踝角度在投篮平面内为真
                arr[i, j, 2] = 1.0
    ser = series_from_frames(arr, side)

    # 投篮侧腕 = 球-腕距离近的一侧
    if side == "left":
        wr, el = 11, 9
    else:
        wr, el = 12, 10
    bd = np.full(K, np.nan)
    for i in range(K):
        bv = b[i]
        wv = p[i].get("LEFT_WRIST" if side == "left" else "RIGHT_WRIST")
        if _finite3(bv) and _finite3(wv):
            bd[i] = float(np.linalg.norm(np.array(bv, float) - np.array(wv, float)))
    fin = np.isfinite(bd)
    if fin.sum() < 5:
        return None, None, "no_ball"
    # release 只在球有效段内找：阈值 = 球-腕距离中位 + 1 英尺（贴手 ~0.5-1ft，出手后 >2ft）
    bd_valid = bd.copy()
    bd_valid[~fin] = np.nan
    seg = bd_valid[np.argmax(fin): len(bd) - np.argmax(fin[::-1])]   # 首个到末个有效帧之间
    thr = float(np.nanmedian(seg)) + 1.0
    rel60 = events.find_release(bd_valid, thr)
    if rel60 is None:
        return None, None, "no_release"
    hip_y = ser["hip_y"]
    knee = ser["knee"]
    dip60 = events.find_dip(hip_y, 0, rel60 + 1)                     # dip 限定在出手之前
    knee_min = float(np.nanmin(knee[np.isfinite(hip_y) & (np.arange(len(knee)) <= rel60)])) \
        if np.isfinite(knee[np.isfinite(hip_y) & (np.arange(len(knee)) <= rel60)]).any() else None
    try:
        set60 = events.find_set_point(ser["elbow"], dip60, rel60)
    except ValueError:
        set60 = None
    torso = ser["torso"]
    torso_ref = float(np.nanmedian(torso[np.isfinite(torso)]))
    base60 = _rolling_base(hip_y, knee, np.isfinite(hip_y), 160.0, 10)
    drop = (hip_y[dip60] - base60[dip60]) / max(torso_ref, 1e-6)

    def ang(series, t):
        return float(series[t]) if np.isfinite(series[t]) else None

    m60 = dict(knee_dip_deg=ang(knee, dip60), hip_dip_deg=ang(ser["hip"], dip60),
               elbow_set_deg=ang(ser["elbow"], set60) if set60 is not None else None,
               shoulder_set_deg=ang(ser["shoulder"], set60) if set60 is not None else None,
               trunk_lean_set_deg=ang(ser["lean"], set60) if set60 is not None else None,
               hip_drop_tl=None if not np.isfinite(drop) else float(drop),
               knee_min_deg=knee_min,
               t_rel_ms=rel60 * 1000.0 / sr)
    # 合理性过滤（事件定位坏 → 不进参考带；计数留痕）
    ok = (m60["knee_dip_deg"] is not None and 50 <= m60["knee_dip_deg"] <= 180
          and m60["hip_drop_tl"] is not None and -0.2 <= m60["hip_drop_tl"] <= 0.6
          and (m60["trunk_lean_set_deg"] is None or abs(m60["trunk_lean_set_deg"]) <= 60)
          and (m60["elbow_set_deg"] is None or 30 <= m60["elbow_set_deg"] <= 180))
    if not ok:
        return None, None, "implausible_events"

    # ---- 干跑 @~2.7fps：抽帧后走 segment_track ----
    k = max(1, int(round(sr / 2.7)))
    idx = np.arange(0, K, k)
    sub = arr[idx]
    seg_frames = [(u, {"kpts": sub[u], "box": (0, 0, 1, 1), "conf": 1.0}) for u in range(len(idx))]
    det_by_thr, primary = {}, None
    for tf in thr_fracs:
        shots, diag = segment_track(seg_frames, side, period_ms=1000.0 * k / sr, thr_dip_frac=tf)
        det = [s for s in shots if s.get("t_dip") is not None]
        det_by_thr[tf] = bool(det)
        if abs(tf - 0.08) < 1e-9:
            primary = (det, diag)
    det, diag = primary if primary else ([], dict(rejections={}))
    t_dip27 = det[0]["t_dip"] if det else None
    t_ext27 = det[0]["t_ext"] if det and det[0]["t_ext"] is not None else None
    reason = det[0].get("reason") if det else (diag["rejections"] and list(diag["rejections"])[0])

    def t_ms(t27):
        return None if t27 is None else idx[t27] * 1000.0 / sr

    dry = dict(detected=bool(det), n_shots=len(det),
               t_dip_ms=t_ms(t_dip27), t_ext_ms=t_ms(t_ext27), reason=reason,
               thr_dip=diag.get("thr_dip"), det_by_thr=det_by_thr)
    err = dict(dip_ms=None, set_ms=None, ext_ms=None)
    if dry["t_dip_ms"] is not None:
        err["dip_ms"] = abs(dry["t_dip_ms"] - dip60 * 1000.0 / sr)
    if dry["t_ext_ms"] is not None:
        err["ext_ms"] = abs(dry["t_ext_ms"] - rel60 * 1000.0 / sr)
    dry.update(err=err, k=k)
    return m60, dry, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/spl-open-data/basketball/freethrow/data")
    ap.add_argument("--sample-per-p", type=int, default=40, help="每人最多评多少球（0=全部）")
    ap.add_argument("--out", default="build/instrument/gate9P_eval.json")
    a = ap.parse_args()

    files = sorted(glob.glob(f"{a.root}/*/*/BB_FT_*.json"))
    by_p = {}
    for f in files:
        pp = Path(f)
        by_p.setdefault((pp.parents[1].name, pp.parents[0].name), []).append(str(pp))
    sel = []
    for key, fs in sorted(by_p.items()):
        sel += fs if a.sample_per_p == 0 else fs[::max(1, len(fs) // a.sample_per_p)][:a.sample_per_p]
    haxis, hsign, votes = dataset_hoop_axis(files[:60])

    per_trial, skip = [], {}
    thr_rates = None
    for f in sel:
        m60, dry, why = eval_trial(f, axis=haxis, sign=hsign, thr_fracs=(0.04, 0.06, 0.08))
        if why:
            skip[why] = skip.get(why, 0) + 1
            continue
        pp = Path(f).parents[0].name
        per_trial.append(dict(participant=pp, src=Path(f).name, m60=m60, dry=dry))
    # 参考带（合并 + 分人）
    haxis, hsign, votes = dataset_hoop_axis(files)
    print(f"数据集朝篮筐轴（多数投票）: {haxis}{'+' if hsign>0 else '-'} | 票: {votes}")
    bands = {}
    for m in V1 + ["knee_min_deg"]:
        vals = np.array([t["m60"].get(m) for t in per_trial if t["m60"].get(m) is not None], float)
        if len(vals) >= 2:
            bands[m] = dict(n=len(vals), p10=float(np.percentile(vals, 10)), p50=float(np.percentile(vals, 50)),
                            p90=float(np.percentile(vals, 90)), mean=float(vals.mean()), sd=float(vals.std(ddof=1)))
        else:
            bands[m] = dict(n=len(vals))
    per_p = {}
    for t in per_trial:
        per_p.setdefault(t["participant"], []).append(t["m60"])
    consistency = {}
    for p, ms in per_p.items():
        row = {}
        for m in V1:
            v = np.array([x[m] for x in ms if x.get(m) is not None], float)
            if len(v) >= 5:
                row[m] = dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)))
        consistency[p] = dict(n_trials=len(ms), metrics=row)
    # 干跑聚合
    det = [t for t in per_trial if t["dry"]["detected"]]
    dry_agg = dict(n=len(per_trial), detected=len(det), rate=len(det) / max(1, len(per_trial)))
    for e in ("dip_ms", "ext_ms"):
        v = np.array([t["dry"]["err"][e] for t in det if t["dry"]["err"].get(e) is not None], float)
        dry_agg[f"{e}_p50"] = float(np.median(v)) if len(v) else None
        dry_agg[f"{e}_p90"] = float(np.percentile(v, 90)) if len(v) else None
    sweep = {}
    for tf in (0.04, 0.06, 0.08):
        c = sum(1 for t in per_trial if t["dry"].get("det_by_thr", {}).get(tf))
        sweep[tf] = dict(rate=c / max(1, len(per_trial)), n=c)
    rep = dict(n_selected=len(sel), skipped=skip, bands=bands, consistency=consistency,
               dry=dry_agg, thr_sweep=sweep)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== 门 9-P 评估摘要 ===")
    print(f"评估 trial: {len(per_trial)}/{len(sel)}（跳过 {skip}）")
    print("参考带（60fps 真值，全部合并）:")
    for m, d in bands.items():
        if d.get("n"):
            print(f"  {m:22s} n={d['n']:3d} p10={d.get('p10', float('nan')):7.2f} p50={d.get('p50', float('nan')):7.2f} p90={d.get('p90', float('nan')):7.2f} sd={d.get('sd', float('nan')):5.2f}")
    print(f"干跑检出率: {dry_agg['detected']}/{dry_agg['n']} = {dry_agg['rate']:.2f} | "
          f"dip误差 p50={dry_agg.get('dip_ms_p50')}ms p90={dry_agg.get('dip_ms_p90')}ms | "
          f"ext误差 p50={dry_agg.get('ext_ms_p50')}ms")
    print("阈值扫描(thr_dip_frac→检出率):", {k: round(v["rate"], 2) for k, v in sweep.items()})
    print("SPL_EVAL_DONE n=%d out=%s" % (len(per_trial), a.out))


if __name__ == "__main__":
    main()
