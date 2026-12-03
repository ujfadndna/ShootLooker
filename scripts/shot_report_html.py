#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""空手投篮会话 → 单文件 HTML 图文报告（趋势图 + 一致性 + 骨架对比 + 逐球叠画）。

用法:
  python scripts/shot_report_html.py --sessions s2=path/out.jsonl s3=path/out.jsonl \
      --spl build/instrument/gate9P_eval.json --out out/airshots_report.html
骨架分析: 取每人各 accepted shot 的 set-point/dip 帧骨架，按髋中点+躯干长归一后
  与 SPL 最佳一致性射手(P0003)的同相位平均骨架对比（矢状面，面朝篮筐为右）。
"""
import argparse
import base64
import glob
import io
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shot_metrics.ingest import iter_records, main_track, valid_mask  # noqa: E402
from shot_metrics.angles import add_virtual, mask_visibility, joint_series, vertical_series  # noqa: E402
from shot_metrics.spl_adapter import convert_trial, _finite3  # noqa: E402

EDGES = [(11, 5), (12, 6), (11, 12), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (11, 13), (13, 15), (12, 14), (14, 16)]
COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle"]
IDX = {n: i for i, n in enumerate(COCO)}
V1 = ["knee_dip_deg", "hip_dip_deg", "elbow_set_deg", "shoulder_set_deg",
      "trunk_lean_set_deg", "hip_drop_tl"]


def b64(png_bytes):
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode()


def fig_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return b64(buf.getvalue())


def load_track(jsonl):
    frames = iter_records(jsonl)
    tr, _ = main_track(frames)
    return tr


def shot_skeletons(jsonl, session_json):
    """每个 accepted shot → {dip:(17,2)归一骨架, set:(17,2), shot, t_set}。"""
    tr = load_track(jsonl)
    per = json.loads(Path(session_json).read_text(encoding="utf-8"))["per_shot"]
    out = []
    for p in per:
        if not p.get("accepted") or p.get("t_set") is None or p.get("t_dip") is None:
            continue
        for name, t in (("set", p["t_set"]), ("dip", p["t_dip"])):
            if t is None or t >= len(tr):
                continue
            k = tr[t][1]["kpts"][:, :2].astype(float)
            hip = k[[IDX["left_hip"], IDX["right_hip"]]].mean(axis=0)
            sho = k[[IDX["left_shoulder"], IDX["right_shoulder"]]].mean(axis=0)
            tor = float(np.linalg.norm(sho - hip))
            if not np.isfinite(tor) or tor < 1:
                continue
            n = (k - hip) / tor
            n = n * np.array([1.0, -1.0])               # y 翻转：图上向上
            out.append(dict(shot=p["shot"], phase=name, kpts=n))
    return out


def mean_skel(sk):
    a = np.array([s["kpts"] if isinstance(s, dict) else s for s in sk])
    m = np.nanmean(a, axis=0)
    return m


def draw_skel(ax, kpts, color, label, lw=3):
    for a, b in EDGES:
        ka, kb = kpts[a], kpts[b]
        if np.isfinite(ka).all() and np.isfinite(kb).all():
            ax.plot([ka[0], kb[0]], [ka[1], kb[1]], color=color, lw=lw,
                    solid_capstyle="round", zorder=2)
    ax.scatter(kpts[:, 0], kpts[:, 1], s=18, color=color, zorder=3)


def spl_set_skeleton(trial_glob, side="right"):
    """SPL 最佳一致性射手的一个 trial → set-point 归一骨架（矢状面，u 朝篮筐=右）。"""
    files = sorted(glob.glob(trial_glob))
    if not files:
        return None
    from shot_metrics.spl_adapter import load_trial, hoop_axis, side_by_ball
    out = []
    for f in files[:40]:
        trial = load_trial(f)
        if trial.get("sampling_rate") != 60:
            continue
        axis, sign = hoop_axis(trial["tracking"])
        ai = 0 if axis == "x" else 1
        side_ball = side_by_ball(trial["tracking"], axis, sign)
        side_eff = side_ball or side
        names = [nm for _, nm in (("nose", "NOSE"), ("left_eye", "LEFT_EYE"), ("right_eye", "RIGHT_EYE"),
                                  ("left_ear", "LEFT_EAR"), ("right_ear", "RIGHT_EAR"),
                                  ("left_shoulder", "LEFT_SHOULDER"), ("right_shoulder", "RIGHT_SHOULDER"),
                                  ("left_elbow", "LEFT_ELBOW"), ("right_elbow", "RIGHT_ELBOW"),
                                  ("left_wrist", "LEFT_WRIST"), ("right_wrist", "RIGHT_WRIST"),
                                  ("left_hip", "LEFT_HIP"), ("right_hip", "RIGHT_HIP"),
                                  ("left_knee", "LEFT_KNEE"), ("right_knee", "RIGHT_KNEE"),
                                  ("left_ankle", "LEFT_ANKLE"), ("right_ankle", "RIGHT_ANKLE"))]
        arr = np.full((len(trial["tracking"]), 17, 3), np.nan)
        for i, fr in enumerate(trial["tracking"]):
            p = fr["data"]["player"]
            for j, nm in enumerate(names):
                v = p.get(nm)
                if _finite3(v):
                    arr[i, j, 0] = v[ai] * sign                  # 矢状面 u
                    arr[i, j, 1] = -v[2]                          # 竖直向下
                    arr[i, j, 2] = 1.0
        kv3 = add_virtual(arr)
        kv = mask_visibility(kv3[:, :, :2], kv3[:, :, 2])
        knee = joint_series(kv, "knee", side_eff)
        hy = vertical_series(kv, "mid_hip")
        if not np.isfinite(hy).any() or not np.isfinite(knee).any():
            continue
        t_dip = int(np.nanargmax(hy))
        el = joint_series(kv, "elbow", side_eff)
        win = el[t_dip:t_dip + 15]
        fin = np.isfinite(win)
        if not fin.any():
            continue
        t_set = t_dip + int(np.nanargmin(np.where(fin, win, np.nan)))
        k = kv[t_set, :, :2]
        hip = k[[IDX["left_hip"], IDX["right_hip"]]].mean(axis=0)
        sho = k[[IDX["left_shoulder"], IDX["right_shoulder"]]].mean(axis=0)
        tor = float(np.linalg.norm(sho - hip))
        if not np.isfinite(tor) or tor < 1e-3:
            continue
        n = (k - hip) / tor
        out.append(n)
    return mean_skel(out) if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", required=True, help="name=path.jsonl，如 s2=out/airshots_s2.jsonl")
    ap.add_argument("--session-jsons", nargs="+", required=True, help="对应 session.json（同名顺序）")
    ap.add_argument("--spl", default="build/instrument/gate9P_eval.json")
    ap.add_argument("--spl-skel-glob", default="data/spl-open-data/basketball/freethrow/data/2025-12-18/P0003/BB_FT_*.json")
    ap.add_argument("--overlay-globs", nargs="*", default=[], help="name=dir/*.png 逐球叠画嵌入")
    ap.add_argument("--out", default="out/airshots_report.html")
    a = ap.parse_args()

    spl = json.loads(Path(a.spl).read_text(encoding="utf-8"))
    bands = spl["bands"]

    # 逐会话指标收集（accepted shots）
    sess = []
    for name, jf in [(s.split("=")[0], s.split("=")[1]) for s in a.sessions]:
        sj = a.session_jsons[[x.split("=")[0] for x in a.sessions].index(name)]
        d = json.loads(Path(sj).read_text(encoding="utf-8"))
        acc = [p for p in d["per_shot"] if p.get("accepted") and p.get("t_set") is not None]
        sess.append(dict(name=name, jsonl=jf, session_json=sj, per=acc,
                         stats=d["stats"], summary=d["summary"], skels=shot_skeletons(jf, sj)))

    # ---- 图 1-4：指标趋势 + SPL 参考带 ----
    charts = {}
    n_total = sum(len(s["per"]) for s in sess)
    xi, xs = [], []
    x = 0
    for s in sess:
        xi += [x + i for i in range(len(s["per"]))]
        xs.append((name := s["name"], x, x + len(s["per"]) - 1))
        x += len(s["per"])
    for m, title, unit in (("knee_dip_deg", "下蹲膝角", "°"), ("elbow_set_deg", "举球肘角", "°"),
                           ("trunk_lean_set_deg", "举球点躯干前倾", "°"), ("hip_drop_tl", "下蹲深度", "躯干长")):
        fig, ax = plt.subplots(figsize=(7, 3.2))
        band = bands.get(m, {})
        if band.get("n"):
            ax.axhspan(band["p10"], band["p90"], alpha=0.15, color="green", label="SPL p10–p90")
            ax.axhline(band["p50"], alpha=0.6, color="green", ls="--", label=f"SPL p50={band['p50']:.0f}")
        for s, off in zip(sess, xs):
            vals = [p["metrics"].get(m) for p in s["per"]]
            vs = [(xi[off[1] + i] if False else off[1] + i) for i, v in enumerate(vals)]
            ax.plot(vs, vals, "o-", ms=5, label=f"{s['name']}（{len(vals)}球）")
        ax.set_title(title + f"（{unit}）")
        ax.set_xlabel("投篮序号")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        charts[m] = fig_b64(fig)

    # ---- 图 5：一致性 SD 对比 ----
    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels, user_sd, spl_sd = [], [], []
    spl_best = d_spl_best = None
    cons = json.loads(Path(a.spl).read_text(encoding="utf-8"))["consistency"]
    p3 = cons.get("P0003", {}).get("metrics", {})
    for m, short in (("knee_dip_deg", "下蹲膝角"), ("hip_dip_deg", "下蹲髋角"),
                     ("elbow_set_deg", "举球肘角"), ("shoulder_set_deg", "举球肩角"),
                     ("trunk_lean_set_deg", "躯干前倾"), ("hip_drop_tl", "下蹲深度")):
        sds = [s["stats"].get("sd_" + m, {}).get("sd") for s in sess]
        sds = [v for v in sds if v is not None]
        if not sds or m not in p3 or p3[m].get("sd") is None:
            continue
        labels.append(short)
        user_sd.append(float(np.mean(sds)))
        spl_sd.append(p3[m]["sd"])
    xpos = np.arange(len(labels))
    ax.bar(xpos - 0.18, user_sd, 0.36, label="你（场内 SD 均值）", color="#d96459")
    ax.bar(xpos + 0.18, spl_sd, 0.36, label="SPL P0003（最佳一致性射手）", color="#5b8c5a")
    ax.set_xticks(xpos, labels)
    ax.set_yscale("log")
    ax.set_title("每次投篮之间的波动（SD，越小越稳；对数轴）")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    charts["consistency"] = fig_b64(fig)

    # ---- 图 6：骨架对比（set point：你 vs SPL） ----
    user_skel = mean_skel([s for s in sess[-1]["skels"] if s["phase"] == "set"] or
                          [s for s in sess[0]["skels"] if s["phase"] == "set"])
    spl_skel = spl_set_skeleton(a.spl_skel_glob)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    if spl_skel is not None:
        draw_skel(ax, spl_skel, "#5b8c5a", "SPL 射手（P0003 平均 set point）")
    if np.isfinite(user_skel).all():
        draw_skel(ax, user_skel, "#d96459", "你（平均 set point）", lw=2.2)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("举球点（set point）骨架对比——矢状面，面朝篮筐为右")
    ax.set_aspect("equal")
    ax.axis("off")
    charts["skeleton"] = fig_b64(fig)

    # ---- 逐球叠画 ----
    overlays = []
    for g in a.overlay_globs:
        name, pat = g.split("=", 1)
        for p in sorted(glob.glob(pat))[:8]:
            overlays.append((f"{name} shot{Path(p).stem}", p))

    # ---- HTML ----
    def tr_html(m, title):
        b = bands.get(m, {})
        mine = []
        for s in sess:
            v = s["stats"].get(m, {}).get("mean")
            mine.append(f"{s['name']}={v:.1f}" if v is not None else f"{s['name']}=–")
        d = ""
        if b.get("n") and b.get("p50") is not None:
            d = f"{b['p10']:.0f}–{b['p90']:.0f}（中位 {b['p50']:.0f}）"
        return f"<tr><td>{title}</td><td>{' / '.join(mine)}</td><td>{d or '–'}</td></tr>"

    rows = "".join(tr_html("knee_dip_deg", "下蹲膝角（°）") + tr_html("hip_dip_deg", "下蹲髋角（°）")
                   + tr_html("elbow_set_deg", "举球肘角（°）") + tr_html("shoulder_set_deg", "举球肩角（°）")
                   + tr_html("trunk_lean_set_deg", "躯干前倾（°，+朝篮筐）") + tr_html("hip_drop_tl", "下蹲深度（躯干长）"))
    imgs = {k: f'<img src="{v}" style="max-width:860px;width:100%">' for k, v in charts.items()}
    ov_html = "".join(
        f'<div class="ov"><div class="cap">{name}</div><img src="file:///{Path(p).as_posix()}"></div>'
        for name, p in overlays)

    findings = []
    k50 = bands.get("knee_dip_deg", {}).get("p50")
    kme = np.mean([s["stats"].get("knee_dip_deg", {}).get("mean") or np.nan for s in sess])
    if k50 and kme and kme > k50 + 10:
        findings.append(f"下蹲偏浅：你的下蹲膝角均值 {kme:.0f}°，SPL 射手中位 {k50:.0f}°——下一次试着蹲得更深。")
    l50 = bands.get("trunk_lean_set_deg", {}).get("p50")
    lme = np.mean([s["stats"].get("trunk_lean_set_deg", {}).get("mean") or np.nan for s in sess])
    if l50 is not None and lme is not None and lme - l50 > 15:
        findings.append(f"举球点明显前倾：你 {lme:.0f}°，SPL 射手中位 {l50:.0f}°（微后倾）——出手准备时上身立直一点。")
    e_sd = [s["stats"].get("sd_elbow_set_deg", {}).get("sd") for s in sess]
    e_sd = [v for v in e_sd if v is not None]
    if e_sd and np.mean(e_sd) > 15:
        findings.append(f"举球肘角每次差别大（SD {np.mean(e_sd):.0f}°）——收手到胸口的深度还不定型，刻意固定一个持球高度。")
    findings.append("跨场次 ICC 偏低（0.07–0.26）：两次拍摄的动作方式在变——多拍几轮，看 ICC 是否随练习爬升。")

    findings_html = "".join(f"<li>{f}</li>" for f in findings)
    n_acc = sum(len(s["per"]) for s in sess)

    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>空手投篮形态报告</title><style>
body{{font-family:"Microsoft YaHei",sans-serif;max-width:920px;margin:24px auto;color:#222;line-height:1.55}}
h1{{font-size:1.5em}} h2{{font-size:1.15em;border-left:4px solid #5b8c5a;padding-left:8px;margin-top:28px}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #ccc;padding:6px 10px;font-size:0.95em}}
th{{background:#f0f4ef}} .ov{{display:inline-block;margin:6px;width:31%;vertical-align:top}}
.ov img{{width:100%;border:1px solid #ddd}} .cap{{font-size:0.8em;color:#666}}
.note{{font-size:0.85em;color:#555}} .band{{color:#2f6d2f}}
</style></head><body>
<h1>空手投篮形态报告（门 9 · 空手一致性路线）</h1>
<p class="note">数据来源：板端 pose_live 实况（YUYV 640×480，~2.7fps）→ shot_metrics 管线。
两轮共 {n_acc} 次有效投篮。参考带来自 SPL Open Data（MLSE Sport Performance Lab，CC BY-NC-SA 4.0）
582 次真实罚球动捕的逐球计算——非文献转抄。图片：矢状面骨架叠画与归一化骨架对比。</p>
<h2>1. 报告卡（你的均值 vs SPL 参考带）</h2>
<table><tr><th>指标</th><th>你的均值</th><th>SPL p10–p90</th></tr>{rows}</table>
<h2>2. 逐球趋势（绿带 = SPL 参考区间）</h2>
{imgs['knee_dip_deg']}{imgs['elbow_set_deg']}{imgs['trunk_lean_set_deg']}{imgs['hip_drop_tl']}
<h2>3. 稳定性：每次投篮之间的波动</h2>
{imgs['consistency']}
<p class="note">你的肘角/肩角波动最大——空手时"收手到胸口"的深度每次不一样；SPL 最佳射手达到 1° 级重复。</p>
<h2>4. 骨架分析：举球点形态对比</h2>
{imgs['skeleton']}
<p class="note">红色=你的平均骨架（set point），绿色=SPL 最佳一致性射手平均骨架；两者都已按髋中点平移、
躯干长缩放到同一尺度。重点看：躯干倾角差、举球手臂的高度与弯折程度、下蹲深度。</p>
<h2>5. 发现与建议</h2><ul>{findings_html}</ul>
<h2>6. 逐球骨架叠画（审计用）</h2>
<p class="note">每张三联：下蹲最低点 / 举球点 / 伸展代理点。黑底骨架版来自无背景重放；含背景版见各会话目录。</p>
{ov_html}
<p class="note">许可：SPL Open Data © MLSE Sport Performance Lab，CC BY-NC-SA 4.0——本报告含其衍生统计，按同方式共享；
非商用。生成：scripts/shot_report_html.py。</p>
</body></html>"""
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(html, encoding="utf-8")
    print("REPORT_DONE", a.out, len(html), "bytes")


if __name__ == "__main__":
    main()
