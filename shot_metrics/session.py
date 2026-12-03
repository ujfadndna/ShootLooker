# -*- coding: utf-8 -*-
"""逐次投篮指标 + 整场汇总（v1-now 族的 mean/sd、可用率）。

NaN 是"缺测"不是 0：mask_visibility 置 NaN 后 joint_series 传播，nanmean/nanstd 聚合；
周期未知（sim-replay）时 t_dip_to_release_ms = None（JSON 里为 null）。
"""
import numpy as np

from .angles import (add_virtual, joint_series, mask_visibility, torso_series,
                     trunk_lean_series, vertical_series)
from .dictionary import by_tier, metric
from .ingest import estimate_period, detect_side, main_track, iter_records, valid_mask, track_arrays
from .segment import segment_track

# v1-now 的 6 个逐次指标（sd_* 由它们的整场 sd 得到）
V1_INSTANT = ("knee_dip_deg", "hip_dip_deg", "hip_drop_tl",
              "elbow_set_deg", "shoulder_set_deg", "trunk_lean_set_deg")


def _f(x):
    """NaN → None（JSON null），其余转 float。"""
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else x


def compute_shot_metrics(kv, base, torso_ref, side, hoop_dir, period_ms, shot):
    """一次投篮的指标字典（内部值为 float 或 NaN；t_dip_to_release_ms 周期未知时 None）。

    kv: mask_visibility 后的 (T, 19, 2)（含虚拟点）；shot: segment 的 shot dict。
    """
    t_dip, t_set, t_ext = shot["t_dip"], shot["t_set"], shot["t_ext"]
    n = kv.shape[0]
    m = {k: float("nan") for k in V1_INSTANT}
    m["elbow_release_deg"] = float("nan")
    m["hip_rise_tl"] = float("nan")
    knee = joint_series(kv, "knee", side)
    hip = joint_series(kv, "hip", side)
    elbow = joint_series(kv, "elbow", side)
    sho = joint_series(kv, "shoulder", side)
    lean = trunk_lean_series(kv)
    hip_y = vertical_series(kv, "mid_hip")

    if t_dip is not None:
        m["knee_dip_deg"] = knee[t_dip]
        m["hip_dip_deg"] = hip[t_dip]
        m["hip_drop_tl"] = (hip_y[t_dip] - base[t_dip]) / torso_ref
    if t_set is not None:
        m["elbow_set_deg"] = elbow[t_set]
        m["shoulder_set_deg"] = sho[t_set]
        m["trunk_lean_set_deg"] = lean[t_set] * float(hoop_dir)   # hoop_dir=-1 时翻号（向篮筐为正）
    if t_ext is not None:
        m["elbow_release_deg"] = elbow[t_ext]
        seg = hip_y[t_ext:min(t_ext + 3, n)]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            m["hip_rise_tl"] = (hip_y[t_dip] - float(np.min(seg))) / torso_ref
        m["t_dip_to_release_ms"] = (None if not period_ms
                                    else float((t_ext - t_dip) * period_ms))
    else:
        m["t_dip_to_release_ms"] = None
    return m


def _nan_stats(vals):
    """(n, mean, sd)：NaN 剔除；sd 用 ddof=1 且样本 ≥2，否则 None。"""
    v = np.asarray([x for x in vals if x is not None], float)
    v = v[np.isfinite(v)]
    n = int(v.size)
    mean = float(v.mean()) if n else None
    sd = float(v.std(ddof=1)) if n >= 2 else None
    return n, mean, sd


def run_pipeline(path, fps_override=None, **seg_kwargs):
    """JSONL → 接入 + 分段 + 指标 + 汇总。返回 dict（cli.report 与测试共用）。"""
    frames = iter_records(path)
    period_ms, fps_suspect = estimate_period(frames, fps_override=fps_override)
    track, others = main_track(frames)
    side = detect_side(track)
    side_final = side if side in ("left", "right") else "right"
    side_ambiguous = side == "ambiguous"

    _, kpts = track_arrays(track)
    kv3 = add_virtual(kpts)
    kv = mask_visibility(kv3[:, :, :2], kv3[:, :, 2])
    torso = torso_series(kv)
    valid = valid_mask(track, side_final)
    tv = torso[valid & np.isfinite(torso)]

    shots_raw, diag = segment_track(track, side_final, period_ms=period_ms, **seg_kwargs)
    torso_ref = diag.get("torso_ref") or (float(np.median(tv)) if tv.size else float("nan"))
    base = diag.get("base")

    per_shot = []
    for si, sh in enumerate(shots_raw):
        mm = compute_shot_metrics(kv, base, torso_ref, side_final, seg_kwargs.get("hoop_dir", 1),
                                  period_ms, sh) if sh["t_dip"] is not None else {}
        entry = dict(shot=si + 1, u_dip=None, u_set=None, u_ext=None,
                     t_dip=sh["t_dip"], t_set=sh["t_set"], t_ext=sh["t_ext"],
                     reason=sh["reason"], accepted=sh["accepted"],
                     dip_frame_valid=sh["dip_frame_valid"], metrics={})
        if sh["t_dip"] is not None:
            us = [u for u, _ in track]
            entry["u_dip"] = us[sh["t_dip"]]
            entry["u_set"] = us[sh["t_set"]] if sh["t_set"] is not None else None
            entry["u_ext"] = us[sh["t_ext"]] if sh["t_ext"] is not None else None
            entry["metrics"] = {k: _f(v) for k, v in mm.items()}
        per_shot.append(entry)

    accepted = [p for p in per_shot if p["accepted"]]
    rejected = [p for p in per_shot if not p["accepted"]]
    hist = dict(diag.get("rejections", {}))
    # 可用率 = 接受 / (接受 + 带下蹲的拒绝)：static_crouch / lost_track 在 t_dip 前就被拒，
    # 不在 per_shot 里，从直方图取；其余拒绝（no_extension / no_flexion）已带 crouch。
    rejected_with_crouch = len(rejected) + hist.get("static_crouch", 0) + hist.get("lost_track", 0)
    denom = len(accepted) + rejected_with_crouch
    availability = (len(accepted) / denom) if denom else None

    stats = {}
    for mid in V1_INSTANT:
        n, mean, sd = _nan_stats([p["metrics"].get(mid) for p in accepted])
        stats[mid] = dict(n=n, mean=mean, sd=sd, sigma_target=metric(mid).sigma_target)
        sd_id = "sd_" + mid
        n2, _, sd2 = _nan_stats([p["metrics"].get(mid) for p in accepted])
        stats[sd_id] = dict(n=n2, mean=None, sd=sd2, sigma_target=metric(sd_id).sigma_target)
    for mid in by_tier("research-now"):
        n, mean, sd = _nan_stats([p["metrics"].get(mid) for p in accepted])
        stats[mid] = dict(n=n, mean=mean, sd=sd, sigma_target=metric(mid).sigma_target)

    summary = dict(jsonl=str(path), n_frames_unique=len(frames), n_track_frames=len(track),
                   others_count=others, side=side, side_ambiguous=side_ambiguous,
                   period_ms=period_ms, fps_suspect=bool(fps_suspect),
                   torso_ref=torso_ref, outcome=diag.get("outcome"),
                   n_accepted=len(accepted), n_rejected=len(rejected),
                   rejections=hist, availability=availability)
    return dict(frames=frames, track=track, kpts_kv=kv, side=side_final, shots_raw=shots_raw,
                per_shot=per_shot, summary=summary, stats=stats, diag=diag)
