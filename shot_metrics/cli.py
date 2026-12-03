# -*- coding: utf-8 -*-
"""shot_metrics CLI：check / hold / diff / report 四个子命令（门 9-0/9b/9c/9d）。

每个子命令：写 JSON 证据 → 打印一两行人类摘要 → 末行哨兵
`SHOT_METRICS_DONE cmd=<name> result=<PASS|FAIL|REPORT|ERROR>`。
check/hold/diff 判 FAIL 时退出码 1；report 恒 REPORT（退出码 0）；异常 ERROR（退出码 2）。
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import overlay
from .agreement import bland_altman, icc_2_1
from .angles import (add_virtual, joint_series, mask_visibility, torso_series,
                     trunk_lean_series, vertical_series)
from .dictionary import metric
from .ingest import detect_side, iter_records, main_track, parse_persons, valid_mask, track_arrays
from .segment import _rolling_base
from .session import V1_INSTANT, run_pipeline

DEFAULT_HOLD = "build/instrument/gate9b_hold.json"


def _sentinel(cmd, result):
    print(f"SHOT_METRICS_DONE cmd={cmd} result={result}")


def _sanitize(o):
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    if isinstance(o, (np.bool_, np.integer)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, np.floating):
        return float(o)
    return o


def _dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def _kv_series(track, side):
    """主轨迹 → (kv, valid, {series})，供 check/hold 用。"""
    _, kpts = track_arrays(track)
    kv3 = add_virtual(kpts)
    kv = mask_visibility(kv3[:, :, :2], kv3[:, :, 2])
    valid = valid_mask(track, side)
    return kv, valid, dict(knee=joint_series(kv, "knee", side), hip=joint_series(kv, "hip", side),
                           elbow=joint_series(kv, "elbow", side), shoulder=joint_series(kv, "shoulder", side),
                           lean=trunk_lean_series(kv), hip_y=vertical_series(kv, "mid_hip"),
                           torso=torso_series(kv))


# ---------------------------------------------------------------- check（门 9-0 前置）
def cmd_check(path, out="build/instrument/gate9_precond.json", vis_thr=0.5):
    frames = iter_records(path)
    n_frames_person = sum(1 for f in frames if parse_persons(f["obj"]))
    track, others = main_track(frames)
    side = detect_side(track)
    side_eff = side if side in ("left", "right") else "right"

    def frac_valid(sd):
        if not track:
            return None
        vm = valid_mask(track, sd)
        confs = [p["conf"] for _, p in track]
        keep = [i for i, c in enumerate(confs) if c >= 0.25]
        if not keep:
            return None
        return float(np.mean([vm[i] for i in keep]))

    valid_frac = frac_valid(side_eff)
    side_used = side_eff
    if side == "ambiguous" and track:
        fl, fr = frac_valid("left"), frac_valid("right")
        cands = [(v, s) for v, s in ((fl, "left"), (fr, "right")) if v is not None]
        if cands:
            valid_frac, side_used = max(cands)

    inbox_vals, box_h = [], []
    for _, p in track:
        if p["conf"] < 0.25:
            continue
        x1, y1, x2, y2 = p["box"]
        mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        k = p["kpts"]
        vis = k[:, 2] > vis_thr
        if vis.any():
            pts = k[vis, :2]
            inside = ((pts[:, 0] >= x1 - mx) & (pts[:, 0] <= x2 + mx)
                      & (pts[:, 1] >= y1 - my) & (pts[:, 1] <= y2 + my))
            inbox_vals.append(float(np.mean(inside)))
        box_h.append(y2 - y1)
    inbox_frac = float(np.mean(inbox_vals)) if inbox_vals else None
    h_p50 = float(np.median(box_h)) if box_h else None
    ok_n = n_frames_person >= 30
    ok_valid = valid_frac is not None and valid_frac >= 0.95
    ok_inbox = inbox_frac is not None and inbox_frac >= 0.95
    verdict = "PASS" if (ok_n and ok_valid and ok_inbox) else "FAIL"
    rep = dict(jsonl=str(path), cmd="check", verdict=verdict,
               n_frames_unique=len(frames), n_frames_with_person=n_frames_person,
               n_track_persons=len(track), side=side, side_used=side_used,
               frac_8joint_valid=valid_frac, frac_inbox=inbox_frac,
               box_h_p50=h_p50, scale_warn=bool(h_p50 is not None and h_p50 < 384),
               thresholds=dict(min_frames=30, min_valid=0.95, min_inbox=0.95, box_h_warn=384))
    _dump(out, rep)
    print(f"check: 唯一带人帧 {n_frames_person}，8关节有效率 {valid_frac}，落框率 {inbox_frac}，"
          f"框高p50 {h_p50} → {verdict}")
    _sentinel("check", verdict)
    return 0 if verdict == "PASS" else 1


# ---------------------------------------------------------------- hold（门 9b 静态噪声底）
def hold_stats(path, vis_thr=0.5, shift_px=1.0, min_run=10, hoop_dir=1, pool_all=False, skip=0):
    frames = iter_records(path)
    track, others = main_track(frames)
    if skip > 0:
        track = track[skip:]                              # 跳过开头过渡帧（摆姿势阶段）
    side = detect_side(track)
    side = side if side in ("left", "right") else "right"
    kv, valid, ser = _kv_series(track, side)
    tv = ser["torso"][valid & np.isfinite(ser["torso"])]
    torso_ref = float(np.median(tv)) if tv.size else float("nan")
    knee_stand, base_win = 160.0, 8
    base = _rolling_base(ser["hip_y"], ser["knee"], valid, knee_stand, window=base_win)
    mh = ser["hip_y"]                                            # mid_hip y
    mh_x = kv[:, -2, 0]                                          # mid_hip x
    if pool_all:
        # 全帧池化：活人无法纹丝不动，姿势保持的合计稳定性（真实晃动+测量噪声）本就是教练关心的量；
        # 相比静止段判据，本模式不挑帧，SD 天然含人体自然晃动（口径见 docs/shot_metrics.md §6）。
        runs = [[t for t in range(len(track)) if valid[t]]]
    else:
        runs, cur = [], []
        for t in range(len(track)):
            if t > 0 and valid[t] and valid[t - 1] and np.isfinite(mh[t]) and np.isfinite(mh[t - 1]):
                d = float(np.hypot(mh[t] - mh[t - 1], mh_x[t] - mh_x[t - 1]))
                if d < shift_px:
                    cur.append(t)
                    continue
            if len(cur) >= min_run:
                runs.append(cur)
            cur = [t] if valid[t] else []
        if len(cur) >= min_run:
            runs.append(cur)

    pool = {m: [] for m in V1_INSTANT}
    for r in runs:
        for t in r:
            pool["knee_dip_deg"].append(ser["knee"][t])
            pool["hip_dip_deg"].append(ser["hip"][t])
            pool["elbow_set_deg"].append(ser["elbow"][t])
            pool["shoulder_set_deg"].append(ser["shoulder"][t])
            pool["trunk_lean_set_deg"].append(ser["lean"][t] * float(hoop_dir))
            pool["hip_drop_tl"].append((ser["hip_y"][t] - base[t]) / torso_ref)
    metrics = {}
    for mid, vals in pool.items():
        v = np.asarray(vals, float)
        v = v[np.isfinite(v)]
        n = int(v.size)
        metrics[mid] = dict(n=n,
                            mean=float(v.mean()) if n else None,
                            sd=float(v.std(ddof=1)) if n >= 2 else None,
                            sigma_target=metric(mid).sigma_target)
    return dict(jsonl=str(path), side=side, torso_ref=torso_ref, n_frames=len(track),
                n_valid=int(valid.sum()), n_runs=len(runs), run_lengths=[len(r) for r in runs],
                shift_px=shift_px, min_run=min_run, metrics=metrics)


def pairwise_noise(path, hoop_dir=1, buckets=(300.0, 384.0)):
    """相邻帧差近似噪声底：相邻两帧都有效、指标都有限的配对取 |Δ|，SD/√2 ≈ 单帧噪声（含小动作污染）。

    按框高 buckets 分桶（<300 / 300–384 / ≥384 src px）。9b 的正判据仍是静止段 hold；本模式用于
    动态素材（9-S(iii)）看噪声随人物尺度的方向。hip_drop_tl 用髋 y 直接差分（基线在差分中消掉）。
    """
    frames = iter_records(path)
    track, _ = main_track(frames)
    side = detect_side(track)
    side = side if side in ("left", "right") else "right"
    kv, valid, ser = _kv_series(track, side)
    torso_ref = float(np.nanmedian(ser["torso"][valid & np.isfinite(ser["torso"])])) \
        if np.isfinite(ser["torso"][valid]).any() else float("nan")
    series = dict(knee_dip_deg=ser["knee"], hip_dip_deg=ser["hip"], elbow_set_deg=ser["elbow"],
                  shoulder_set_deg=ser["shoulder"], trunk_lean_set_deg=ser["lean"] * float(hoop_dir),
                  hip_drop_tl=ser["hip_y"] / torso_ref)
    box_h = np.array([p["box"][3] - p["box"][1] for _, p in track], float)
    blabels = ("0-<300px", "300-384px", ">=384px")
    bidx = np.digitize(box_h, buckets).clip(0, 2)
    pool = {b: {m: [] for m in series} for b in blabels}
    for t in range(1, len(track)):
        if not (valid[t] and valid[t - 1]):
            continue
        b = blabels[int(bidx[t])]
        for m, s in series.items():
            a1, a0 = s[t], s[t - 1]
            if np.isfinite(a1) and np.isfinite(a0):
                pool[b][m].append(abs(float(a1) - float(a0)))
    buckets_out = {}
    for b in blabels:
        buckets_out[b] = {m: dict(n=len(arr),
                                  noise_sd=float(np.std(arr, ddof=1) / np.sqrt(2.0)) if len(arr) >= 2 else None,
                                  sigma_target=metric(m).sigma_target)
                          for m, arr in pool[b].items()}
    return dict(jsonl=str(path), cmd="hold", mode="pairwise", side=side,
                n_track=len(track), bucket_edges=list(buckets), buckets=buckets_out)


def cmd_hold(path, out=DEFAULT_HOLD, shift_px=1.0, min_run=10, pairwise=False, pool_all=False, skip=0):
    if pairwise:
        rep = pairwise_noise(path)
        rep["cmd"] = "hold"
        _dump(out, rep)
        parts = []
        for b, mm in rep["buckets"].items():
            inner = "；".join(f"{m}: n={d['n']} sd={d['noise_sd']}" for m, d in mm.items() if d["n"])
            parts.append(f"[{b}] {inner}" if inner else f"[{b}] 无样本")
        print("hold--pairwise: 相邻帧差近似噪声底（含小动作污染，不作 9b 判据）")
        for p in parts:
            print("  " + p)
        _sentinel("hold", "REPORT")
        return 0

    rep = hold_stats(path, shift_px=shift_px, min_run=min_run, pool_all=pool_all, skip=skip)
    rep["pool"] = "all_valid" if pool_all else "static_runs"
    rep["cmd"] = "hold"
    big = [(m, d) for m, d in rep["metrics"].items() if d["n"] >= 20]
    if not big:
        rep["verdict"] = "FAIL(insufficient)"
        rep["detail"] = "没有任何 v1 指标凑满 20 个静止样本"
    else:
        bad = [(m, d) for m, d in big if d["sd"] is None or d["sd"] > d["sigma_target"]]
        rep["verdict"] = "FAIL(scale)" if bad else "PASS"
        rep["over_target"] = {m: d["sd"] for m, d in bad}
    verdict = rep["verdict"]
    _dump(out, rep)
    print(f"hold: 静止段 {rep['n_runs']} 个 {rep['run_lengths']}，"
          + "；".join(f"{m}: sd={d['sd']}" for m, d in rep["metrics"].items())
          + f" → {verdict}")
    _sentinel("hold", "PASS" if verdict == "PASS" else "FAIL")
    return 0 if verdict == "PASS" else 1


# ---------------------------------------------------------------- diff（门 9c 可分辨）
def cmd_diff(a, b, sd_json=DEFAULT_HOLD, out="build/instrument/gate9c_diff.json", skip=0):
    sa = hold_stats(a, pool_all=True, skip=skip)
    sb = hold_stats(b, pool_all=True, skip=skip)
    hold = json.loads(Path(sd_json).read_text(encoding="utf-8")) if Path(sd_json).exists() else {}
    hm = hold.get("metrics", {})
    floor_kind = "hold_sd"
    if not hm and hold.get("buckets"):
        # pairwise 噪声底格式：取样本最多的桶作为仪器噪声（σ_target 的"测量 1σ"口径）
        best = max(hold["buckets"].values(), key=lambda mm: sum(d["n"] for d in mm.values()))
        hm = {m: dict(sd=d["noise_sd"]) for m, d in best.items()}
        floor_kind = "pairwise_noise_sd"
    rows = {}
    all_pass, n_eval = True, 0
    for mid in V1_INSTANT:
        ma, mb = sa["metrics"][mid]["mean"], sb["metrics"][mid]["mean"]
        sd = (hm.get(mid) or {}).get("sd")
        if sd is None or ma is None or mb is None:
            rows[mid] = dict(mean_a=ma, mean_b=mb, sd_hold=sd, delta=None, ok=None,
                             note="hold sd 或均值缺测，未判")
            continue
        d = abs(ma - mb)
        ok = bool(d >= 3.0 * sd)
        rows[mid] = dict(mean_a=ma, mean_b=mb, sd_hold=sd, delta=d, threshold=3.0 * sd, ok=ok)
        n_eval += 1
        all_pass &= ok
    verdict = "PASS" if (n_eval > 0 and all_pass) else "FAIL"
    rep = dict(cmd="diff", a=str(a), b=str(b), sd_json=str(sd_json), floor_kind=floor_kind, verdict=verdict,
               metrics=rows, n_evaluated=n_eval)
    _dump(out, rep)
    parts = []
    for m, r in rows.items():
        if r["delta"] is None:
            parts.append(f"{m}: 缺测")
        else:
            mark = "≥3sd" if r.get("ok") else "<3sd"
            parts.append(f"{m}: Δ={r['delta']:.2f} {mark}(阈 {r['threshold']:.2f})")
    print("diff: " + "；".join(parts) + f" → {verdict}")
    _sentinel("diff", verdict)
    return 0 if verdict == "PASS" else 1


# ---------------------------------------------------------------- report（门 9d 重测）
def cmd_report(path, path2=None, out_dir=None, frames_dir=None, src_base=None,
               fps_override=None, hoop_dir=1, ext_window=5):
    stem = Path(path).stem
    out_dir = Path(out_dir) if out_dir else Path("build/shot_metrics") / stem
    res = run_pipeline(path, fps_override=fps_override, hoop_dir=hoop_dir, ext_window=ext_window)
    session_doc = dict(summary=res["summary"], stats=res["stats"], per_shot=res["per_shot"])
    if path2:
        res2 = run_pipeline(path2, fps_override=fps_override, hoop_dir=hoop_dir, ext_window=ext_window)
        acc_a = [p for p in res["per_shot"] if p["accepted"]]
        acc_b = [p for p in res2["per_shot"] if p["accepted"]]
        agreement = {}
        for mid in V1_INSTANT:
            pairs = [(a["metrics"].get(mid), b["metrics"].get(mid))
                     for a, b in zip(acc_a, acc_b)
                     if a["metrics"].get(mid) is not None and b["metrics"].get(mid) is not None]
            if len(pairs) >= 3:
                va = [p[0] for p in pairs]
                vb = [p[1] for p in pairs]
                agreement[mid] = dict(n_pairs=len(pairs),
                                      icc_2_1=float(icc_2_1(np.column_stack([va, vb]))),
                                      bland_altman=bland_altman(va, vb))
        session_doc["agreement"] = dict(jsonl_a=str(path), jsonl_b=str(path2),
                                        n_shots_a=len(acc_a), n_shots_b=len(acc_b), metrics=agreement)
    _dump(out_dir / "session.json", session_doc)
    n_png = 0
    for p in res["per_shot"]:
        if p["accepted"] and p["t_dip"] is not None:
            overlay.shot_sheet(p, res["track"], out_dir / f"shot{p['shot']:02d}.png",
                               frames_dir=frames_dir, src_base=src_base)
            n_png += 1
    s = res["summary"]
    lines = [f"侧别 {s['side']}" + ("（存疑）" if s["side_ambiguous"] else "")
             + f"，唯一帧 {s['n_frames_unique']}，轨迹帧 {s['n_track_frames']}"
             + (f"，周期 {s['period_ms']:.0f} ms" + ("（口径存疑 fps_suspect）" if s['fps_suspect'] else "")
                if s["period_ms"] else "，周期未知（sim-replay）"),
             f"投篮 {s['n_accepted']} 次接受 / {s['n_rejected']} 次拒绝"
             + (f"，拒绝原因 {s['rejections']}" if s["rejections"] else "")
             + f"，可用率 {s['availability']}",
             "均值 " + "；".join(f"{m}={d['mean']}" for m, d in res["stats"].items()
                                if d["mean"] is not None and not m.startswith("sd_"))]
    print("\n".join(lines))
    print(f"逐次与汇总已写 {out_dir/'session.json'}，叠画 {n_png} 张 → {out_dir}/")
    _sentinel("report", "REPORT")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shot_metrics", description="投篮姿态指标：接入/分段/指标/证据")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="门 9-0 前置：唯一带人帧数 / 8关节有效率 / 落框率 / 框高")
    p.add_argument("jsonl")
    p.add_argument("--out", default="build/instrument/gate9_precond.json")
    p.set_defaults(fn=lambda a: cmd_check(a.jsonl, out=a.out))

    p = sub.add_parser("hold", help="门 9b：准静态噪声底（各 v1 指标 SD vs sigma_target）；--pairwise 用相邻帧差近似")
    p.add_argument("jsonl")
    p.add_argument("--out", default=DEFAULT_HOLD)
    p.add_argument("--shift-px", type=float, default=1.0)
    p.add_argument("--min-run", type=int, default=10)
    p.add_argument("--pairwise", action="store_true", help="相邻帧差近似噪声底（按框高分桶，动态素材用）")
    p.add_argument("--pool-all", action="store_true", help="池化全部有效帧（活人姿势保持口径，含自然晃动）")
    p.add_argument("--skip", type=int, default=0, help="跳过开头 N 个唯一帧（摆姿势过渡）")
    p.set_defaults(fn=lambda a: cmd_hold(a.jsonl, out=a.out, shift_px=a.shift_px, min_run=a.min_run,
                                         pairwise=a.pairwise, pool_all=a.pool_all, skip=a.skip))

    p = sub.add_parser("diff", help="门 9c：两段均值差 vs 3×SD(hold)（池化全部有效帧）")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--sd-json", default=DEFAULT_HOLD)
    p.add_argument("--out", default="build/instrument/gate9c_diff.json")
    p.add_argument("--skip", type=int, default=0, help="两个文件都跳过开头 N 个唯一帧")
    p.set_defaults(fn=lambda a: cmd_diff(a.a, a.b, sd_json=a.sd_json, out=a.out, skip=a.skip))

    p = sub.add_parser("report", help="门 9d：逐次指标 + 汇总 + 三联叠画（+ 两次重测一致性）")
    p.add_argument("jsonl")
    p.add_argument("jsonl2", nargs="?")
    p.add_argument("--out", default=None)
    p.add_argument("--frames-dir", default=None)
    p.add_argument("--src-base", default=None)
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--hoop-dir", type=int, default=1, choices=(-1, 1))
    p.add_argument("--ext-window", type=int, default=5, help="dip 后向后找伸展代理的帧窗（2.7fps 空手动作可加大）")
    p.set_defaults(fn=lambda a: cmd_report(a.jsonl, a.jsonl2, out_dir=a.out,
                                           frames_dir=a.frames_dir, src_base=a.src_base,
                                           fps_override=a.fps, hoop_dir=a.hoop_dir,
                                           ext_window=a.ext_window))

    args = ap.parse_args(argv)
    try:
        return int(args.fn(args))
    except SystemExit:
        raise
    except Exception as exc:  # 任何失败都要有哨兵与证据路径意识
        import traceback
        traceback.print_exc()
        print(f"ERROR: {type(exc).__name__}: {exc}")
        _sentinel(args.cmd, "ERROR")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
