# -*- coding: utf-8 -*-
"""投篮分段：髋高 + 投篮侧肘角状态机（IDLE → CROUCH → RISE → 不应期）。

尺度免标定：torso_ref = 有效帧躯干长的 nanmedian；thr_dip = 0.08·torso_ref、thr_rise = 0.04·torso_ref；
站立基线 base[u] = 膝 ≥160° 帧上髋 y 的 8 帧滚动中位（无膝直帧则退回全部有效帧）。

拒绝原因（进 diag.rejections 直方图；有 t_dip 的也进 shots，reason 标注）：
  static_crouch       低位 >8 帧（蹲住不起）
  lost_track          crouch 中连续 >2 帧无效
  no_extension        dip 后伸臂不足（肘 <150° 或区间全 NaN）
  no_flexion          (t_dip, t_ext) 内没有 ≤130° 的屈肘帧
  set_point_unresolved 不拒绝：dip 指标保留、set 指标 NaN（dip→ext 严格中间不足 2 帧）
整场无 crouch → shots=[] 且 diag.outcome="NO_MOTION"。
"""
import numpy as np

from . import events
from .angles import add_virtual, joint_series, mask_visibility, torso_series, vertical_series
from .ingest import track_arrays, valid_mask


def _rolling_base(hip_y, knee, valid, knee_stand, window=8):
    """(T,) base：每个有效帧取其前 window 帧（含自身）内膝直帧 hip_y 的中位；窗口内无膝直帧
    退回窗口内全部有效帧；仍无 → NaN。无效帧 → NaN。"""
    n = len(hip_y)
    base = np.full(n, np.nan)
    ok = valid & np.isfinite(hip_y) & np.isfinite(knee) & (knee >= knee_stand)
    for i in range(n):
        if not (valid[i] and np.isfinite(hip_y[i])):
            continue
        lo = max(0, i - window + 1)
        seg = hip_y[lo:i + 1][ok[lo:i + 1]]
        if not np.any(np.isfinite(seg)):
            seg = hip_y[lo:i + 1][valid[lo:i + 1]]
        if np.any(np.isfinite(seg)):
            base[i] = float(np.nanmedian(seg))
    return base


def segment_track(track, side, hoop_dir=1, period_ms=None, thr_dip_frac=0.08, thr_rise_frac=0.04,
                  knee_stand=160.0, knee_crouch=150.0, knee_ext=150.0, knee_flex=130.0,
                  max_low=8, max_invalid=2, refractory=6, ext_window=5):
    """主轨迹 → (shots, diag)。

    shots: [{t_dip, t_set(或 None), t_ext(或 None), reason(None=接受；set_point_unresolved 也算接受),
             dip_frame_valid, accepted}, ...]（帧号 = 主轨迹内序号 0..T-1）。
    diag:  阈值、base 数组、有效帧数、拒绝直方图、outcome（"OK"/"NO_MOTION"）。
    """
    diag = dict(side=side, hoop_dir=hoop_dir, torso_ref=None, thr_dip=None, thr_rise=None,
                base=None, n_frames=len(track), n_valid=0, rejections={}, outcome="NO_MOTION")
    n = len(track)
    if n == 0:
        return [], diag
    _, kpts = track_arrays(track)
    kv3 = add_virtual(kpts)                                  # (T, 19, 3)
    kv = mask_visibility(kv3[:, :, :2], kv3[:, :, 2])        # v<0.5 → NaN
    valid = valid_mask(track, side)
    diag["n_valid"] = int(valid.sum())
    knee = joint_series(kv, "knee", side)
    elbow = joint_series(kv, "elbow", side)
    hip_y = vertical_series(kv, "mid_hip")
    torso = torso_series(kv)

    tv = torso[valid]
    tv = tv[np.isfinite(tv)]
    if tv.size == 0:
        diag["outcome"] = "NO_MOTION"
        diag["rejections"]["no_scale"] = diag["rejections"].get("no_scale", 0) + 1
        return [], diag
    torso_ref = float(np.median(tv))
    thr_dip = thr_dip_frac * torso_ref
    thr_rise = thr_rise_frac * torso_ref
    base = _rolling_base(hip_y, knee, valid, knee_stand)
    diag.update(torso_ref=torso_ref, thr_dip=float(thr_dip), thr_rise=float(thr_rise), base=base)

    shots = []
    hist = {}
    IDLE, CROUCH, REFRACT = "IDLE", "CROUCH", "REFRACTORY"
    state = IDLE
    end_idx = -10 ** 9
    cs = peak_y = peak_idx = low_cnt = inv_cnt = None

    def reject(shot, why):
        hist[why] = hist.get(why, 0) + 1
        shot["reason"] = why
        shot["accepted"] = False
        shots.append(shot)

    def _process_shot(i, t_dip):
        """rise 已触发：定位 t_ext / t_set，产出（接受或拒绝的）shot，进入不应期。"""
        nonlocal state, end_idx
        dip_frame_valid = bool(valid[t_dip]) and bool(np.isfinite(hip_y[t_dip]))
        shot = dict(t_dip=int(t_dip), t_set=None, t_ext=None, reason=None,
                    dip_frame_valid=dip_frame_valid, accepted=False)
        try:
            t_ext = events.find_extension(elbow, t_dip, n, window=ext_window)
        except ValueError:
            reject(shot, "no_extension")
            state, end_idx = REFRACT, i
            return
        shot["t_ext"] = int(t_ext)
        e_ext = elbow[t_ext]
        if not np.isfinite(e_ext) or e_ext < knee_ext:
            reject(shot, "no_extension")
            state, end_idx = REFRACT, i
            return
        mid = [j for j in range(t_dip + 1, t_ext) if np.isfinite(elbow[j]) and elbow[j] <= knee_flex]
        if not mid:
            reject(shot, "no_flexion")
            state, end_idx = REFRACT, i
            return
        try:
            shot["t_set"] = int(events.find_set_point(elbow, t_dip, t_ext))
        except ValueError:
            shot["reason"] = "set_point_unresolved"            # dip 指标保留，set 指标 NaN
        shot["accepted"] = True
        shots.append(shot)
        state, end_idx = REFRACT, int(t_ext)

    for i in range(n):
        v_i = bool(valid[i]) and np.isfinite(hip_y[i]) and np.isfinite(base[i])
        if state == IDLE:
            ok = (v_i and i >= end_idx + refractory and np.isfinite(knee[i])
                  and hip_y[i] - base[i] >= thr_dip and knee[i] <= knee_crouch)
            if ok:
                state = CROUCH
                cs, peak_y, peak_idx = i, float(hip_y[i]), i
                low_cnt, inv_cnt = 1, 0
            continue
        if state == CROUCH:
            if not v_i:
                inv_cnt += 1
                if inv_cnt > max_invalid:
                    reject(dict(t_dip=None, t_set=None, t_ext=None, reason=None,
                                dip_frame_valid=False, accepted=False), "lost_track")
                    state, end_idx = REFRACT, i
                continue
            inv_cnt = 0
            low_cnt += 1
            if hip_y[i] > peak_y:
                peak_y, peak_idx = float(hip_y[i]), i
            if low_cnt > max_low:
                reject(dict(t_dip=None, t_set=None, t_ext=None, reason=None,
                            dip_frame_valid=False, accepted=False), "static_crouch")
                state, end_idx = REFRACT, i
                continue
            if hip_y[i] <= peak_y - thr_rise:
                t_dip = events.find_dip(hip_y, cs, i + 1)      # crouch 段内 hip_y 最大帧
                _process_shot(i, t_dip)
            continue
        if state == REFRACT:
            if (i >= end_idx + refractory and v_i and np.isfinite(knee[i])
                    and knee[i] >= knee_stand and abs(hip_y[i] - base[i]) <= thr_dip / 2.0):
                state = IDLE                                   # 同帧不再触发，下一帧武装完毕

    if state == CROUCH and cs is not None:
        hist["unfinished_crouch"] = hist.get("unfinished_crouch", 0) + 1

    diag["rejections"] = hist
    diag["outcome"] = "OK" if shots else "NO_MOTION"
    return shots, diag
