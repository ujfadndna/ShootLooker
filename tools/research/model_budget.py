#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""候选姿态模型在自家 PL 引擎上的预算筛查 + "人物像素身高 → 关节角噪声"几何表。

一手来源
- 引擎成本式与系数：D:/Yolo_Red/scripts/pose_engine_cost.py、build/instrument/engine_model_pose.md
  （65 层板测 NNLS 重标 @125 MHz：预测 146.4 ms vs 实测 149.0 ms）
      ms = (c_mac·P·t·K + c_px·P·t + c_wdw·2K·t + c_lfw·lfw + c_inw·inw) / 125000，t = ceil(cout/64)
      c = mac 0.418 / px 50.587 / wdw 8.774 / lfw 11.965 / inw 11.685
- 引擎只吃 dense 卷积（groups=1，k∈{1,3}，无空洞）：深度可分离卷积单独计数、不预测（要先给引擎加模式）。
- 预测只含卷积；ARM 胶水 / 预处理 / 解码另计（参考项目 YOLOv8n@320 实测整帧 204.6 ms，其中卷积 149 ms）。
- 人体分段比例：Winter《Biomechanics and Motor Control of Human Movement》第 4 章人体测量表（Dempster 参数）。

用法
  python tools\\research\\model_budget.py models [--device cpu] [--out out/research/model_budget.md]
  python tools\\research\\model_budget.py angles [--out out/research/angle_noise.md]
"""
import argparse
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COEF = dict(mac=0.418, px=50.587, wdw=8.774, lfw=11.965, inw=11.685)
MHZ, LANES, IN_MAX = 125.0, 64, 57344
PEAK_GMAC_S = LANES * MHZ / 1000.0  # 8.0：64 lane × 125 MHz
MMP = Path(__import__("mmpose").__file__).parent / ".mim" / "configs" / "body_2d_keypoint"


def engine_cost(cin, cout, k, hin, win, hout, wout):
    """与参考项目 geom_features 同形。返回 (预测 ms, MAC 数)。"""
    P, K, t = hout * wout, cin * k * k, math.ceil(cout / LANES)
    RSi = (win + 31) & ~31
    resident = cin * hin * RSi <= IN_MAX
    inw = (cin * hin * RSi // 32) if resident else (cin * hout * (RSi // 32) * t if k == 1 else 0)
    lfw = 0 if (resident or k == 1) else cin * hin * (RSi // 32) * t
    cyc = COEF["mac"] * P * t * K + COEF["px"] * P * t + COEF["wdw"] * 2 * K * t + COEF["lfw"] * lfw + COEF["inw"] * inw
    return cyc / (MHZ * 1000.0), P * cin * cout * k * k


def summarize(recs, notes):
    """recs: (cin, cout, k, stride, groups, dilation, hin, win, hout, wout[, tokens])；Linear 以 1×1 卷积形式进来的带 tokens。
    返回一行统计 dict。"""
    dense_ms = dense_mac = dw_mac = other_mac = 0.0
    n_dense = n_dw = n_other = n_linear = 0
    split = [r for r in recs if r[0] * r[2] ** 2 > 2048]        # K>2048 要走 cin 拆分 + int32 部分和
    for cin, cout, k, _s, g, d, hin, win, hout, wout in [r[:10] for r in recs]:
        mac = hout * wout * (cin // g) * cout * k * k
        if g == 1 and k in (1, 3) and d == 1:
            ms, _ = engine_cost(cin, cout, k, hin, win, hout, wout)
            dense_ms, dense_mac, n_dense = dense_ms + ms, dense_mac + mac, n_dense + 1
        elif g == cin and d == 1:
            dw_mac, n_dw = dw_mac + mac, n_dw + 1
        else:
            other_mac, n_other = other_mac + mac, n_other + 1
    n_linear = sum(1 for r in recs if len(r) > 10)
    total = dense_mac + dw_mac + other_mac
    return dict(n_dense=n_dense, n_linear=n_linear, n_dw=n_dw, n_other=n_other, dense_ms=dense_ms, dense_mac=dense_mac / 1e6,
                dw_mac=dw_mac / 1e6, other_mac=other_mac / 1e6, total_mac=total / 1e6,
                floor_ms=total / 1e6 / PEAK_GMAC_S, n_split=len(split), notes=notes)


def run_chain(model, x):
    feats = model.backbone(x)
    if getattr(model, "neck", None) is not None:
        feats = model.neck(feats)
    if getattr(model, "head", None) is not None:
        model.head(feats)


def capture(model, fn):
    import torch
    recs = []

    def conv_hook(mod, inp, out):
        recs.append((mod.in_channels, mod.out_channels, mod.kernel_size[0], mod.stride[0], mod.groups,
                     mod.dilation[0], inp[0].shape[2], inp[0].shape[3], out.shape[2], out.shape[3]))

    def linear_hook(mod, inp, out):
        # Linear(in→out) 作用在最后一维、共 N 个"token"：等价于对 N 个像素做 1×1 卷积 cin=in, cout=out
        n_tok = out.numel() // out.shape[-1]
        recs.append((mod.in_features, mod.out_features, 1, 1, 1, 1, n_tok, 1, n_tok, 1, n_tok))

    hs = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    hs += [m.register_forward_hook(linear_hook) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    try:
        fn()
    finally:
        for h in hs:
            h.remove()
    return recs


def cmd_models(a):
    import torch
    rows = []

    def add(name, inp, model, fn, notes=""):
        recs = capture(model, fn)
        rows.append((name, inp, summarize(recs, notes)))
        print("done", name, inp, flush=True)

    # 校准点：同一成本式在参考项目里的两个已知答案（板测 149.0 ms；关键点分支预测后 160.6 ms）。
    # nc=1 与板上导出的模型一致（默认 yaml 是 80 类，检测头会多出约 20 ms）。
    from ultralytics.nn.tasks import DetectionModel, PoseModel
    for name, cls, yml, size, note in (
            ("YOLOv8n 检测 [校准]", DetectionModel, "yolov8n.yaml", 320, "板测 149.0 ms"),
            ("YOLOv8n-pose [校准]", PoseModel, "yolov8n-pose.yaml", 320, "参考预测 160.6 ms"),
            ("YOLOv8n-pose", PoseModel, "yolov8n-pose.yaml", 256, ""), ("YOLOv8n-pose", PoseModel, "yolov8n-pose.yaml", 192, ""),
            ("YOLO11n-pose", PoseModel, "yolo11n-pose.yaml", 320, ""), ("YOLO11n-pose", PoseModel, "yolo11n-pose.yaml", 256, ""),
            ("YOLO26n-pose", PoseModel, "yolo26n-pose.yaml", 320, ""), ("YOLO26n-pose", PoseModel, "yolo26n-pose.yaml", 256, "")):
        net = cls(yml, nc=1, verbose=False).eval()
        add(name, (size, size), net, lambda: net(torch.zeros(1, 3, size, size)), note)
        del net

    from mmpose.apis import init_model
    specs = [
        # SimCC 头的 Linear 尺寸写死在配置里，384x288 档要用对应配置
        ("RTMPose-t", "rtmpose/coco/rtmpose-t_8xb256-420e_coco-256x192.py", [(192, 256)]),
        ("RTMPose-s", "rtmpose/coco/rtmpose-s_8xb256-420e_coco-256x192.py", [(192, 256)]),
        ("RTMPose-m", "rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py", [(192, 256)]),
        ("RTMPose-m", "rtmpose/coco/rtmpose-m_8xb256-420e_coco-384x288.py", [(288, 384)]),
        ("RTMPose-l", "rtmpose/coco/rtmpose-l_8xb256-420e_coco-256x192.py", [(192, 256)]),
        ("td-hm cspnext-tiny udp", "topdown_heatmap/coco/cspnext-tiny_udp_8xb256-210e_coco-256x192.py", [(192, 256)]),
        ("td-hm resnet50", "topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("td-hm mobilenetv2", "topdown_heatmap/coco/td-hm_mobilenetv2_8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("td-hm shufflenetv2", "topdown_heatmap/coco/td-hm_shufflenetv2_8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("td-hm litehrnet-18", "topdown_heatmap/coco/td-hm_litehrnet-18_8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("td-hm litehrnet-30", "topdown_heatmap/coco/td-hm_litehrnet-30_8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("td-hm hrnet-w32", "topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("td-hm cpm", "topdown_heatmap/coco/td-hm_cpm_8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("td-hm alexnet", "topdown_heatmap/coco/td-hm_alexnet_8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("simcc resnet50", "simcc/coco/simcc_res50_8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("simcc mobilenetv2 wo-deconv", "simcc/coco/simcc_mobilenetv2_wo-deconv-8xb64-210e_coco-256x192.py", [(192, 256)]),
        ("RTMO-t body7", "rtmo/body7/rtmo-t_8xb32-600e_body7-416x416.py", [(416, 416)]),
        ("RTMO-s", "rtmo/coco/rtmo-s_8xb32-600e_coco-640x640.py", [(640, 640)]),
        ("RTMO-m", "rtmo/coco/rtmo-m_16xb16-600e_coco-640x640.py", [(640, 640)]),
        ("YOLOX-Pose tiny", "yoloxpose/coco/yoloxpose_tiny_4xb64-300e_coco-416.py", [(416, 416)]),
        ("YOLOX-Pose s", "yoloxpose/coco/yoloxpose_s_8xb32-300e_coco-640.py", [(640, 640)]),
    ]
    for name, cfg, sizes in specs:
        try:
            model = init_model(str(MMP / cfg), None, device=a.device)
        except Exception as exc:  # noqa: BLE001 —— 单个模型建不起来不影响其它候选
            print("INIT_FAIL", name, repr(exc)[:200])
            continue
        for w, h in sizes:
            try:
                add(name, (w, h), model, lambda: run_chain(model, torch.zeros(1, 3, h, w)))
            except Exception as exc:  # noqa: BLE001
                print("RUN_FAIL", name, (w, h), repr(exc)[:200])
        del model

    lines = ["# 候选姿态模型 × 自家引擎预算（卷积部分，@125 MHz）", "",
             "- 成本式/系数：`D:/Yolo_Red/scripts/pose_engine_cost.py` 的 R@125 重标（65 层 NNLS，预测 146.4 vs 实测 149.0 ms）。",
             "- `预测 ms` 只含引擎原生的 dense 卷积（groups=1，k=1/3，无空洞）与按 1×1 卷积折算的全连接层；`dw MAC` 是深度可分离卷积，引擎目前跑不了，未计入预测。",
             "- `MAC 地板` = 全部卷积 MAC ÷ 8 GMAC/s（64 lane × 125 MHz 的理论上限）。ARM 胶水 / 预处理 / 解码不在表内。",
             "- `FPS(仅卷积)` = 1000 / 预测 ms，是上限不是实测。", "",
             "| 模型 | 输入 | dense 层(+Linear) | dw 层 | dense MAC | dw MAC | 其它 MAC | 预测 ms | MAC 地板 ms | FPS(仅卷积) | 备注 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, inp, s in rows:
        note = s["notes"]
        if s["n_split"]:
            note = (note + "；" if note else "") + "%d 层 K>2048 需 cin 拆分" % s["n_split"]
        lines.append("| %s | %d×%d | %d(+%d) | %d | %.1f M | %.1f M | %.1f M | %.1f | %.1f | %.1f | %s |" % (
            name, inp[0], inp[1], s["n_dense"], s["n_linear"], s["n_dw"], s["dense_mac"], s["dw_mac"], s["other_mac"],
            s["dense_ms"], s["floor_ms"], 1000.0 / s["dense_ms"] if s["dense_ms"] else 0.0, note))
    lines += ["", "引擎每帧预算（卷积占空比按 100% 算）：25 fps → 40 ms；15 fps → 67 ms；10 fps → 100 ms；5 fps → 200 ms。"]
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


# 人体分段长度 / 身高（Winter 第 4 章，Dempster 参数）；躯干取髋(0.530H)到肩峰(0.818H)
SEG = {"upper_arm": 0.186, "forearm": 0.146, "hand": 0.108, "thigh": 0.245, "shank": 0.246,
       "trunk(hip→shoulder)": 0.818 - 0.530}
JOINTS = [("肘 90°", "upper_arm", "forearm", 90.0), ("肩 90°", "trunk(hip→shoulder)", "upper_arm", 90.0),
          ("髋 90°", "trunk(hip→shoulder)", "thigh", 90.0), ("膝 90°", "thigh", "shank", 90.0),
          ("肘 170°（近伸直/出手）", "upper_arm", "forearm", 170.0), ("膝 170°（近伸直/起跳）", "thigh", "shank", 170.0)]


def angle_sigma_deg(sig_px, h_px, la, lb, theta_deg):
    """三点两段夹角的 1σ（度）：σ²·(1/a² + 1/b² − 2cosθ/(ab))，坐标噪声 i.i.d. N(0, σ²)。
    θ 是解剖学关节角（两段近端→远端向量 u、v 的夹角为 180°−θ；Var(δαv−δαu) = σ²(1/a²+1/b²+2cos(180°−θ)/ab)）。
    θ=180° 时最大：(1/a+1/b)²；且一阶偏差 ≈ −0.8·σθ（噪声只会把"伸直"量成"弯"）。"""
    a, b = la * h_px, lb * h_px
    var = sig_px ** 2 * (1.0 / a ** 2 + 1.0 / b ** 2 - 2.0 * math.cos(math.radians(theta_deg)) / (a * b))
    return math.degrees(math.sqrt(var))


def cmd_angles(a):
    lines = ["# 人物像素身高 → 关节角 1σ 噪声（度）", "",
             "公式：σθ = σpx·√(1/a² + 1/b² − 2cosθ/(ab))，a/b 为两段在图中的像素长度；段长按身高的 Winter/Dempster 比例。",
             "θ 为解剖学关节角（伸直 = 180°）：越接近伸直越敏感，且一阶系统偏差 ≈ −0.8·σθ（噪声只会把\"伸直\"量成\"弯\"）。",
             "关键点坐标噪声 σpx 取 1 / 2 / 3 px（模型输入尺度）。",
             "要分辨文献里的效应量（命中 vs 不命中肘角差 2–6°，个体 SD 3–4°），测量 1σ 应 ≤ 1–1.5°。", ""]
    for sig in (1.0, 2.0, 3.0):
        lines += ["## σpx = %.0f px" % sig, "", "| 人物身高 H(px) | " + " | ".join(j[0] for j in JOINTS) + " |",
                  "|---|" + "---|" * len(JOINTS)]
        for h in (128, 192, 256, 384, 512, 640, 768):
            cells = ["%.1f" % angle_sigma_deg(sig, h, SEG[j[1]], SEG[j[2]], j[3]) for j in JOINTS]
            lines.append("| %d | %s |" % (h, " | ".join(cells)))
        lines.append("")
    lines += ["## 关节转速 × 帧间隔 = 每帧转过的角度（度）", "",
              "文献（França 2021 综述）：肘峰值角速度 637–1212 °/s，腕约 1500–1731 °/s。", "",
              "| 帧率 (fps) | 帧间隔 ms | 肘 640 °/s | 肘 900 °/s | 肘 1212 °/s | 腕 1500 °/s |", "|---|---|---|---|---|---|"]
    for fps in (4.5, 10, 25, 30, 60, 120, 240):
        dt = 1000.0 / fps
        lines.append("| %.1f | %.0f | %.1f | %.1f | %.1f | %.1f |" % (fps, dt, 640 * dt / 1000, 900 * dt / 1000,
                                                                      1212 * dt / 1000, 1500 * dt / 1000))
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("models")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=str(ROOT / "out" / "research" / "model_budget.md"))
    p = sub.add_parser("angles")
    p.add_argument("--out", default=str(ROOT / "out" / "research" / "angle_noise.md"))
    a = ap.parse_args()
    {"models": cmd_models, "angles": cmd_angles}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
