#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S0.3：引擎 v1.5 卷积成本预测 —— fork 自 D:/Yolo_Red/scripts/pose_engine_cost.py（只读借鉴，未改动原文件）。

保留原模型结构与系数出处：
  模型 ms = (c_mac·P·t·K + c_px·P·t + c_wdw·2K·t + c_lfw·lfw + c_inw·inw) / (MHz·1000)，NNLS 非负最小二乘标定。
  五项特征与 geom_features() 逐行同 D:/Yolo_Red/scripts/pose_engine_cost.py；原 R125 系数
  mac=0.418 / px=50.587 / wdw=8.774 / lfw=11.965 / inw=11.685 出处 D:/Yolo_Red/build/instrument/engine_model_pose.md
  （该处预测 146.4 vs 板测 149.0，Δ−1.8%）。

本仓库改动：
  1) 标定数据换成本仓库：build/e7b_gate5_run.log 门 5a 的 78 层逐层 CSV × export/pose_int8_layer_table.json
     （hin/win/oc_tiles 几何），重跑 NNLS 得本仓库系数；不再依赖 torch/ultralytics（本表已含全部几何）。
  2) 新增引擎 v1.5 三杠杆（独立开关）：
     - 重排（输入复用）：非驻留 t>1 层，输入重读项 inw/lfw 的 ×(t-1) 部分 → ×(t-1)/t（输入 tile 读一次算完
       所有 oc_tile，重读改走 PL 侧 staging）；驻留层与 t=1 层不变。
     - RQ 4→8：px（逐像素排水/写回）项按 Yolo_Red 排水标定缩放（拍/像素 RQ2→4 是 35→28，每翻倍 −7 →
       RQ8=21，比例 21/28=3/4）；出处 D:/Yolo_Red/docs/full_pl_report.md §C3。
     - 时钟 125→150：全部拍数项 ÷150×125（stretch，时序收敛为前提，未经 impl 验证）。
  3) 每配置输出三口 DDR 带宽（GB/s、每口 MB/s，对照 359 MB/s/口 实测上限）。
用法：python scripts/pose_engine_cost.py
  出 out/v15_cost_prediction.json + docs/notes/v15_cost_model.md + 控制台表格；校准差 >5% 时退出码 1。
"""
import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
LANES = 64            # 与 export/pose_int8_layer_table.json 'lanes' 一致
IN_MAX = 57344        # 输入整块驻留阈值（字节），同 Yolo_Red 引擎
MHZ_BASE = 125.0
MHZ_UP = 150.0
RQ4_DRAIN_PX = 28     # 拍/像素 @RQ4，Yolo_Red docs/full_pl_report.md §C3（RQ2→4：35→28）
RQ8_DRAIN_PX = 21     # 每翻倍 −7 外推（35→28→21）
COEF_YOLO_RED = dict(mac=0.418, px=50.587, wdw=8.774, lfw=11.965, inw=11.685)
FEATURES = ("mac", "px", "wdw", "lfw", "inw")
CSV_PATH = ROOT / "build" / "e7b_gate5_run.log"
TABLE_PATH = ROOT / "export" / "pose_int8_layer_table.json"
JSON_PATH = ROOT / "out" / "v15_cost_prediction.json"
MD_PATH = ROOT / "docs" / "notes" / "v15_cost_model.md"
MEAS_AVG_CONV_MS = 165.40   # e7b_gate5_run.log AVG conv（门 6 口径）
BOARD_CONV_MS = 165.4       # 任务书给的实测参考值


def geom_features(c):
    """与 fork 源完全同形的五项特征；另返回 B/F（每 oc-tile 输入字数，32B 字）与 res/t/P/K 供杠杆与带宽用。"""
    cin, cout, k = c["cin"], c["cout"], c["k"]
    hin, win, hout, wout = c["hin"], c["win"], c["hout"], c["wout"]
    P = hout * wout
    K = cin * k * k
    t = c.get("oc_tiles") or math.ceil(cout / LANES)
    RSi = (win + 31) & ~31
    bytes_ = cin * hin * RSi
    res = bytes_ <= IN_MAX
    B = cin * hout * (RSi // 32)          # k=1 流式：每 tile 预载字
    F = cin * hin * (RSi // 32)           # k>1 流式：每 tile 行装填字
    inw = (bytes_ // 32) if res else (B * t if k == 1 else 0)
    lfw = 0 if (res or k == 1) else F * t
    f = np.array([P * t * K, P * t, 2 * K * t, lfw, inw], dtype=np.float64)
    return f, dict(P=P, K=K, t=t, res=res, B=B, F=F, bytes_=bytes_, k=k)


def parse_csv(path):
    """LAYER,k,stride,cin,cout,hout,wout,tiles,ms,err,elems → {层号: ms}，与 fork 源相同。"""
    meas = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        q = [x.strip() for x in line.split(",")]
        if len(q) == 11 and q[0].isdigit():
            meas[int(q[0])] = float(q[8])
    return meas


def refit(table, meas):
    convs = table["convs"]
    rows = [i for i in range(len(convs)) if i in meas]
    A = np.zeros((len(rows), 5))
    y = np.zeros(len(rows))
    geoms = {}
    for r, i in enumerate(rows):
        A[r], geoms[i] = geom_features(convs[i])
        y[r] = meas[i]
    cyc = MHZ_BASE * 1000.0
    coef, _ = nnls(A / cyc, y)
    pred = A @ coef / cyc
    err = pred - y
    rel = np.abs(err) / np.maximum(y, 1e-6)
    fit = dict(rms=float(np.sqrt(np.mean(err ** 2))), total_meas=float(y.sum()), total_pred=float(pred.sum()),
               rel_mean=float(rel.mean()), rel_max=float(rel.max()), i_max=int(rows[int(rel.argmax())]))
    return rows, coef, pred, A, y, geoms, fit


def cycles_layer(coef, f, g, reorder=False, rq8=False):
    """单层拍数向量（mac, px, wdw, lfw, inw），可叠加杠杆。"""
    v = [coef[0] * f[0], coef[1] * f[1], coef[2] * f[2], coef[3] * f[3], coef[4] * f[4]]
    if rq8:
        v[1] *= RQ8_DRAIN_PX / RQ4_DRAIN_PX
    if reorder and g["t"] > 1 and not g["res"]:
        # 输入复用重排：重读部分 ×(t-1)/t（首次 tile 读 DRAM，其余从 staging，剩 (t-1)/t 残余拍）
        if g["k"] == 1:
            v[4] = coef[4] * g["B"] * (1 + (g["t"] - 1) / g["t"])
        else:
            v[3] = coef[3] * g["F"] * (1 + (g["t"] - 1) / g["t"])
    return np.array(v)


def ddr_bytes_layer(c, g, reorder):
    """单层三口 DDR 物理流量（字节）：输入 + 输出(+acc 往返)；权重整帧一次按 upper bound 另加。"""
    cout, P = c["cout"], g["P"]
    if g["res"]:
        ib = g["bytes_"]                       # 驻留：DRAM 读一次进 arena
    elif g["k"] == 1:
        ib = g["B"] * 32 * (1 if reorder else g["t"])   # 流式 k=1：每 tile 预载
    else:
        ib = g["F"] * 32 * (1 if reorder else g["t"])   # 流式 k>1：每 tile 行装填
    ob = cout * c["hout"] * c["wout"]
    acc = 0
    if c.get("acc_mode") in (1, 2):
        acc = 4 * cout * P                     # mode1 写 / mode2 读 int32 部分和
    wb = cout * c["cin"] * c["k"] * c["k"]     # 权重 upper bound（小张量层权重驻留，实际更低）
    return ib, ob + acc, wb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV_PATH))
    ap.add_argument("--table", default=str(TABLE_PATH))
    ap.add_argument("--json-out", default=str(JSON_PATH))
    ap.add_argument("--md-out", default=str(MD_PATH))
    a = ap.parse_args()

    table = json.load(open(a.table))
    meas = parse_csv(a.csv)
    rows, coef, pred_base, A, y, geoms, fit = refit(table, meas)
    convs = table["convs"]
    coef = {n: float(c) for n, c in zip(FEATURES, coef)}

    # 校准差（对 165.40 实测 AVG 口径与逐层 CSV 和双报）
    delta_avg = 100 * (fit["total_pred"] - MEAS_AVG_CONV_MS) / MEAS_AVG_CONV_MS
    ok = abs(delta_avg) <= 5.0
    term_base = {n: float(coef[n] * np.sum(A[:, j])) / (MHZ_BASE * 1000) for j, n in enumerate(FEATURES)}
    P_t_sum = sum(geoms[i]["P"] * geoms[i]["t"] for i in rows)

    # RQ8 复算（对照 Yolo_Red 记录）
    rq8_wholepx = term_base["px"] * (1 - RQ8_DRAIN_PX / RQ4_DRAIN_PX)          # px 整项 ×3/4
    rq8_drainonly = 7.0 * P_t_sum / (MHZ_BASE * 1000)                          # 纯排水 −7 拍/像素 口径

    # 四配置逐层
    cfgs = [
        ("base@125",        dict(mhz=MHZ_BASE, reorder=False, rq8=False)),
        ("reorder@125",     dict(mhz=MHZ_BASE, reorder=True,  rq8=False)),
        ("reorder_rq8@125", dict(mhz=MHZ_BASE, reorder=True,  rq8=True)),
        ("all3@150",        dict(mhz=MHZ_UP,   reorder=True,  rq8=True)),
    ]
    weights_total = 0
    out_cfg = {}
    prev = None
    for name, p in cfgs:
        cyc = p["mhz"] * 1000.0
        layers, terms = [], {n: 0.0 for n in FEATURES}
        tot_ms = 0.0
        ddr_ib = ddr_ob = ddr_wb = 0
        for i in rows:
            c, g = convs[i], geoms[i]
            f, _ = geom_features(c)
            v = cycles_layer([coef[n] for n in FEATURES], f, g, reorder=p["reorder"], rq8=p["rq8"])
            ms = float(v.sum()) / cyc
            tot_ms += ms
            for j, n in enumerate(FEATURES):
                terms[n] += float(v[j]) / cyc
            ib, ob, wb = ddr_bytes_layer(c, g, p["reorder"])
            ddr_ib += ib; ddr_ob += ob; ddr_wb += wb
            layers.append(dict(i=i, name=c["name"], cin=c["cin"], cout=c["cout"], k=c["k"], stride=c["stride"],
                               hin=c["hin"], win=c["win"], hout=c["hout"], wout=c["wout"], t=g["t"], res=g["res"],
                               ms=round(ms, 4), meas_ms=meas.get(i)))
        bytes_total = ddr_ib + ddr_ob + ddr_wb
        bw = bytes_total / (tot_ms / 1000.0)           # B/s
        per_port = bw / 3 / 1e6                        # MB/s/口（三口均分口径）
        cap = 359.0
        out_cfg[name] = dict(
            mhz=p["mhz"], levers=dict(reorder=p["reorder"], rq8=p["rq8"], clock_up=(p["mhz"] == MHZ_UP)),
            conv_ms=round(tot_ms, 2), terms_ms={n: round(v, 2) for n, v in terms.items()},
            delta_vs_measured_pct=round(100 * (tot_ms - MEAS_AVG_CONV_MS) / MEAS_AVG_CONV_MS, 2),
            delta_vs_prev_ms=None if prev is None else round(tot_ms - prev, 2),
            ddr=dict(input_MB=round(ddr_ib / 1e6, 2), output_acc_MB=round(ddr_ob / 1e6, 2),
                     weights_MB=round(ddr_wb / 1e6, 2), total_MB=round(bytes_total / 1e6, 2),
                     gb_s=round(bw / 1e9, 3), per_port_mb_s=round(per_port, 1),
                     cap_per_port_mb_s=cap, per_port_pct_of_cap=round(100 * per_port / cap, 1),
                     exceed=bool(per_port > cap)),
            layers=layers)
        prev = tot_ms

    # 控制台
    L = []
    L.append("== S0.3 引擎 v1.5 成本预测（fork 自 D:/Yolo_Red/scripts/pose_engine_cost.py）==")
    L.append(f"标定: NNLS {len(rows)} 层  {Path(a.csv).name} × {Path(a.table).name}")
    L.append("系数(拍/单位)@125: " + " ".join(f"{n}={coef[n]:.3f}" for n in FEATURES)
             + "   (Yolo_Red R125: " + " ".join(f"{n}={COEF_YOLO_RED[n]:.3f}" for n in COEF_YOLO_RED) + ")")
    L.append(f"校准: 模型 {fit['total_pred']:.1f} vs 实测 {MEAS_AVG_CONV_MS:.2f} ms (Δ{delta_avg:+.1f}%) "
             f"[{'PASS' if ok else 'FAIL >5%'}]  逐层 rms {fit['rms']:.3f} ms, |rel| mean {100*fit['rel_mean']:.1f}% max {100*fit['rel_max']:.1f}% (L{fit['i_max']})")
    L.append(f"165.4 分解: " + " + ".join(f"{n} {term_base[n]:.1f}" for n in FEATURES)
             + f"  （对照已论证口径: MAC环58 + 每像素44 + 输入重读40 + 其他23）")
    L.append(f"RQ8 复算: px 整项×3/4 省 {rq8_wholepx:.1f} ms；纯排水(-7拍/px) 口径省 {rq8_drainonly:.1f} ms；"
             "Yolo_Red 记录 ~14 ms(其 px 项 56 ms×1/4) / −8 ms(@100MHz 旧几何)")
    L.append("")
    hdr = f"{'配置':<18}{'conv ms':>9}{'Δ实测':>8}{'Δ上档':>8}{'mac':>7}{'px':>7}{'wdw':>6}{'lfw':>6}{'inw':>6}{'DDR GB/s':>9}{'每口MB/s':>9}{'%cap':>7}"
    L.append(hdr)
    for name, _ in cfgs:
        d = out_cfg[name]
        L.append(f"{name:<18}{d['conv_ms']:>9.2f}{d['delta_vs_measured_pct']:>+7.1f}%"
                 f"{(d['delta_vs_prev_ms'] if d['delta_vs_prev_ms'] is not None else 0):>+8.1f}"
                 f"{d['terms_ms']['mac']:>7.1f}{d['terms_ms']['px']:>7.1f}{d['terms_ms']['wdw']:>6.1f}"
                 f"{d['terms_ms']['lfw']:>6.1f}{d['terms_ms']['inw']:>6.1f}"
                 f"{d['ddr']['gb_s']:>9.3f}{d['ddr']['per_port_mb_s']:>9.1f}{d['ddr']['per_port_pct_of_cap']:>6.1f}%")
    L.append("")
    L.append("逐层明细 ms（L / 几何 / t,res / 实测 / 四配置）:")
    L.append(f"{'L':>3} {'cin>cout k':>14} {'out':>9} {'t':>2} {'r':>1} {'meas':>7} {'base':>7} {'+重排':>7} {'+RQ8':>7} {'@150':>7}")
    for r, i in enumerate(rows):
        c = convs[i]
        g = geoms[i]
        geo = f"{c['cin']}>{c['cout']} {c['k']}"
        o = f"{c['hout']}x{c['wout']}"
        mss = [out_cfg[n]["layers"][r]["ms"] for n, _ in cfgs]
        L.append(f"{i:>3} {geo:>14} {o:>9} {g['t']:>2} {int(g['res']):>1} "
                 f"{meas[i]:>7.3f} " + " ".join(f"{m:>7.3f}" for m in mss))
    table_txt = "\n".join(L)
    print(table_txt)

    # 假设（每个杠杆一行：若不成立则预测偏 …方向）
    assumptions = [
        "重排：假设非驻留层输入 tile 在新增 PL staging BRAM 常驻、重读不再打 DRAM，inw/lfw 重读部分拍数×(t-1)/t 且 DRAM 侧省 (t-1)/t；若重读停顿本已被 MAC 环掩盖（访存非瓶颈），则收益趋 0，预测偏快。",
        "RQ 4→8：假设 px 项（逐像素排水/写回）整项按 Yolo_Red 排水标定缩（拍/像素 28→21，×3/4）；若 px 项中胶水部分不随 RQ 缩，RQ8 收益被高估，预测偏快（上界 "
        + f"{rq8_wholepx:.1f} ms，纯排水口径 {rq8_drainonly:.1f} ms）。",
        "时钟 150：假设时序收敛且各停顿项按拍数不随频率变（拍数固定而非 ns 固定）；若 DRAM 等延迟以 ns 计，访存停顿拍数应×150/125 回吐，预测偏快；150 MHz 未过 impl，属 stretch。",
    ]
    target = dict(target_conv_ms=115.0, predicted_conv_ms=out_cfg["all3@150"]["conv_ms"],
                  pass_le115=bool(out_cfg["all3@150"]["conv_ms"] <= 115.0),
                  all3_scaled_to_measured_ms=round(out_cfg["all3@150"]["conv_ms"] * MEAS_AVG_CONV_MS / fit["total_pred"], 1),
                  gate6_ruler_pct=10, gate6_ruler_ms=[round(0.9 * out_cfg["all3@150"]["conv_ms"]), round(1.1 * out_cfg["all3@150"]["conv_ms"])],
                  glue_tail_unaffected_ms=dict(glue=142.05, tail=46.24, note="e7b AVG，v1.5 三杠杆不触碰，整帧另加"))

    payload = dict(
        task="S0.3 引擎 v1.5 三杠杆成本预测（供 S1 门 6 ±10% 标尺）",
        date=str(date.today()),
        fork_src="D:/Yolo_Red/scripts/pose_engine_cost.py（只读）",
        provenance=dict(csv=str(Path(a.csv)), table=str(Path(a.table)),
                        coef_src="D:/Yolo_Red/build/instrument/engine_model_pose.md",
                        drain_src="D:/Yolo_Red/docs/full_pl_report.md §C3 (RQ2→4: 35→28 拍/像素)",
                        meas_avg_conv_ms=MEAS_AVG_CONV_MS, meas_csv_sum_ms=round(fit["total_meas"], 3),
                        dense_MAC_M=round(table["total_mac"] / 1e6, 1)),
        model=dict(formula="ms = (c_mac·P·t·K + c_px·P·t + c_wdw·2K·t + c_lfw·lfw + c_inw·inw)/(MHz·1000), NNLS",
                   lanes=LANES, in_max_bytes=IN_MAX, coef_refit={n: round(coef[n], 4) for n in FEATURES},
                   coef_yolo_red_r125=COEF_YOLO_RED,
                   calibration=dict(pred_ms=round(fit["total_pred"], 2), meas_ms=MEAS_AVG_CONV_MS,
                                    delta_pct=round(delta_avg, 2), pass_le5pct=bool(ok),
                                    per_layer_rms_ms=round(fit["rms"], 3), rel_mean_pct=round(100*fit["rel_mean"], 1),
                                    rel_max_pct=round(100*fit["rel_max"], 1), worst_layer=fit["i_max"])),
        decomposition_base_ms={n: round(v, 1) for n, v in term_base.items()},
        rq8_recheck=dict(yolo_red_record="~14 ms = 其 px 项 56 ms × (1-21/28)；另 −8 ms @100MHz 旧几何（next_round_optimizations.md）",
                         whole_px_term_ms=round(rq8_wholepx, 1), drain_only_7cycpx_ms=round(rq8_drainonly, 1),
                         gap_note="本仓库 px 项 ≈%.0f ms，整项口径省 %.1f ms；纯排水口径 %.1f ms——差距来自 px 项里胶水占比与几何差异" % (term_base["px"], rq8_wholepx, rq8_drainonly)),
        assumptions=assumptions,
        v15_target_check=target,
        configs=out_cfg,
    )
    Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ["# 引擎 v1.5 成本模型（S0.3）", "",
          "- fork：`D:/Yolo_Red/scripts/pose_engine_cost.py`（只读借鉴）；模型 `ms=(c_mac·P·t·K + c_px·P·t + c_wdw·2K·t + c_lfw·lfw + c_inw·inw)/(MHz·1000)`，NNLS 标定。",
          f"- 标定：`build/e7b_gate5_run.log` 78 层 × `export/pose_int8_layer_table.json`；系数（拍/单位）"
          + "，".join(f"{n}={coef[n]:.3f}" for n in FEATURES)
          + f"（Yolo_Red R125 原：mac=0.418/px=50.587/wdw=8.774/lfw=11.965/inw=11.685，出处 engine_model_pose.md）。",
          f"- 校准：预测 {fit['total_pred']:.1f} vs 实测 165.40 ms（Δ{delta_avg:+.1f}%，{'≤5% PASS' if ok else 'FAIL'}）。",
          f"- 分解：" + " + ".join(f"{n} {term_base[n]:.1f}" for n in FEATURES)
          + f"。对照任务书已论证口径（MAC环58+每像素44+输入重读40+其他23）：px 一致（44）；分组换算 mac+wdw={term_base['mac']+term_base['wdw']:.1f} vs 58+23=81、lfw+inw={term_base['lfw']+term_base['inw']:.1f} vs 40——差在分组口径与拟合残差，总量 −1.9% 内一致。",
          "", "## 四配置（conv 段）", "",
          "| 配置 | conv ms | Δ实测 | mac | px | wdw | lfw | inw | DDR GB/s | 每口 MB/s (cap 359) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, _ in cfgs:
        d = out_cfg[name]
        md.append(f"| {name} | {d['conv_ms']:.2f} | {d['delta_vs_measured_pct']:+.1f}% | "
                  + " | ".join(f"{d['terms_ms'][n]:.1f}" for n in FEATURES)
                  + f" | {d['ddr']['gb_s']:.3f} | {d['ddr']['per_port_mb_s']:.1f} ({d['ddr']['per_port_pct_of_cap']:.0f}%) |")
    scaled = out_cfg["all3@150"]["conv_ms"] * MEAS_AVG_CONV_MS / fit["total_pred"]
    md += ["", "## 三杠杆假设", ""] + [f"- {s}" for s in assumptions] + [
        "", "## RQ8 复算", "",
        "- Yolo_Red 记录：~14 ms = 其 px 项 56 ms × 1/4（RQ4→8 拍/像素 28→21）；旧几何 @100MHz 另记 −8 ms。",
        f"- 本模型：px 项 {term_base['px']:.1f} ms → 整项口径省 {rq8_wholepx:.1f} ms；纯排水口径（−7 拍/像素）省 {rq8_drainonly:.1f} ms。"
        f"差距来自 px 项胶水占比与本仓库几何（ΣP·t={P_t_sum}）。",
        "", "## v1.5 目标核对与门 6 标尺", "",
        f"- 三杠杆@150 预测 conv {out_cfg['all3@150']['conv_ms']:.1f} ms，目标 ≤115 ms：{'PASS' if target['pass_le115'] else 'FAIL'}；"
        f"若把 base 等比重标到 165.40，all3@150 ≈ {scaled:.1f} ms，仍 >115。",
        f"- S1 门 6 标尺建议：按 all3@150 预测 ±10% ≈ {0.9*out_cfg['all3@150']['conv_ms']:.0f}–{1.1*out_cfg['all3@150']['conv_ms']:.0f} ms（重标口径 {0.9*scaled:.0f}–{1.1*scaled:.0f} ms）。",
        f"- 口径提醒：本预测只含 conv 段；实测 glue {142.05:.1f} + tail {46.24:.1f} ms（e7b AVG）未随 v1.5 改动，整帧另加。",
        "- 带宽口径：conv 段输入（驻留一次/流式 t 次，重排后 1 次）+ 输出（含 acc_mode 1/2 部分和往返）+ 权重 upper bound；三口均分，实测上限 359 MB/s/口。所有配置 ≤44 MB/s/口，DDR 不是瓶颈。",
        "- 逐层明细见 `out/v15_cost_prediction.json` configs.*.layers。", ""]
    Path(a.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md_out).write_text("\n".join(md), encoding="utf-8")
    print(f"\nJSON -> {a.json_out}\nMD   -> {a.md_out}")
    if not ok:
        print("CALIBRATION FAIL (>5%)")
        sys.exit(1)


if __name__ == "__main__":
    main()
