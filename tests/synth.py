# -*- coding: utf-8 -*-
"""合成板端 schema JSONL（确定性，无随机）：2D 火柴人 + 板端字段。

肢体链用"角度自上而下"构造：thigh/shin、upper/fore 两段链的第二段方向 =
(第一段方向 + 180 + 关节角) % 360，所以膝/肘的解剖学内角就等于构造参数（供 test_session 手算对照）。
时间线（唯一帧）：20 站立 → 3 次【蹲起投篮】（相隔 ≥10 站立帧）→ 尾部站立；
每次推理共 3 条完全重复行（ms 同 boxes 同）；另有 1 行 boxes 同 ms 异（不得去重）；
2 行空 boxes；周期 ~370 ms 写在 ms.pre。
"""
import json
import math
from pathlib import Path

BOX = (200.0, 60.0, 440.0, 420.0)          # 框高 360
TORSE_L, THIGH, SHIN, UPPER, FORE = 118.0, 85.0, 85.0, 50.0, 48.0
HIP_X, HIP_Y, HIP_DX, SHO_DX = 330.0, 230.0, 15.0, 25.0
CONF, V = 0.91, 0.9


def _limb(root, ang_deg, length):
    a = math.radians(ang_deg)
    return (root[0] + length * math.sin(a), root[1] + length * math.cos(a))


def _chain(root, a1, joint_ang, l1, l2):
    """两段链：第二段方向 = (a1 + 180 + joint_ang) % 360 → 关节内角 = joint_ang。"""
    j = _limb(root, a1, l1)
    return j, _limb(j, (a1 + 180.0 + joint_ang) % 360.0, l2)


def make_pose(hip_y=HIP_Y, hip_x=HIP_X, lean=0.0, thighR=3.0, kneeR=178.0,
              thighL=-3.0, kneeL=178.0, armR=8.0, elbR=172.0, armL=-8.0, elbL=172.0, v=V):
    """17×3 火柴人：lean>0 = 肩在髋 +x（向篮筐前倾）；投篮侧 = 右（COCO 索引 6/8/10/14/16）。"""
    sh_c = _limb((hip_x, hip_y), 180.0 - lean, TORSE_L)       # 肩中点（从髋向上，前倾 lean）
    hipL, hipR = (hip_x - HIP_DX, hip_y), (hip_x + HIP_DX, hip_y)
    shoL, shoR = (sh_c[0] - SHO_DX, sh_c[1]), (sh_c[0] + SHO_DX, sh_c[1])
    kneeL_p, ankL = _chain(hipL, thighL, kneeL, THIGH, SHIN)
    kneeR_p, ankR = _chain(hipR, thighR, kneeR, THIGH, SHIN)
    elbL_p, wrL = _chain(shoL, armL, elbL, UPPER, FORE)
    elbR_p, wrR = _chain(shoR, armR, elbR, UPPER, FORE)
    head = [(sh_c[0], sh_c[1] - 34.0), (sh_c[0] - 6, sh_c[1] - 38.0), (sh_c[0] + 6, sh_c[1] - 38.0),
            (sh_c[0] - 10, sh_c[1] - 34.0), (sh_c[0] + 10, sh_c[1] - 34.0)]
    pts = head + [shoL, shoR, elbL_p, elbR_p, wrL, wrR, hipL, hipR, kneeL_p, kneeR_p, ankL, ankR]
    return [[round(p[0], 1), round(p[1], 1), v] for p in pts]


def person(pose=None, box=BOX, conf=CONF, v=V):
    """板端 box 行：x1,y1,x2,y2,conf,cls + 17×(kx,ky,v) = 57 数。"""
    k = pose if pose is not None else make_pose(v=v)
    return [box[0], box[1], box[2], box[3], conf, 0] + [c for pt in k for c in pt]


def stray_person(box=(500.0, 100.0, 540.0, 140.0), conf=0.6):
    """小杂框（跟踪干扰项）：17 点都挤在框心。"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return [box[0], box[1], box[2], box[3], conf, 0] + [c for _ in range(17) for c in (cx, cy, 0.7)]


def ms_obj(i, pre=None):
    """阶段耗时：cap+pre+post ≈ 374 ms（落在 370±20 判据内）；pre 显式给定时用原值。"""
    if pre is None:
        pre = 370.0 + (i % 5) * 0.4
    return {"cap": 1.0, "pre": round(pre, 1), "infer": 0.0,
            "post": 3.0, "conv": 12.5, "glue": 3.2, "tail": 2.7}


def frame(i, boxes, pre=None, dev="shootlooker-demo", **extra):
    obj = {"boxes": boxes, "ms": ms_obj(i, pre), "dev": dev, "pose": True,
           "conf": 0.25, "iou": 0.45, "w": 320, "h": 320, "src_w": 640, "src_h": 480,
           "cam_ok": True}
    obj.update(extra)
    return obj


# ---- 姿态相位（一次投篮 7 帧：A 入蹲 B dip C set D E ext F G 举臂）----
A = dict(hip_y=245.0, lean=8.0, thighR=30.0, kneeR=125.0, thighL=-25.0, kneeL=130.0, armR=70.0, elbR=105.0)
B = dict(hip_y=260.0, lean=10.0, thighR=35.0, kneeR=118.0, thighL=-28.0, kneeL=125.0, armR=75.0, elbR=100.0)
C = dict(hip_y=235.0, lean=6.0, thighR=25.0, kneeR=150.0, thighL=-20.0, kneeL=155.0, armR=60.0, elbR=98.0)
D = dict(hip_y=231.0, lean=2.0, thighR=8.0, kneeR=170.0, armR=40.0, elbR=105.0)
E = dict(hip_y=230.0, lean=0.0, thighR=3.0, kneeR=178.0, armR=20.0, elbR=168.0)
F = dict(hip_y=230.0, hip_x=334.0, armR=10.0, elbR=166.0)
G = dict(hip_y=230.0, hip_x=338.0, armR=150.0, elbR=170.0)    # 举臂：右腕高于右肩偏 +x；髋前移
                                                              # （mid_hip 动 >1px，hold 静止段不串进门 9b）
SHOT = (A, B, C, D, E, F, G)


def _idle(i):
    return frame(i, [person(make_pose())])


def unique_frames(n_shots=3, no_extension=False):
    """唯一帧的 obj 列表（顺序即 u 序；主轨迹含杂框干扰 2 帧）。"""
    objs, i = [], 0
    for _ in range(11):
        objs.append(_idle(i)); i += 1
    objs.append(frame(i, [person(make_pose())], pre=369.5))   # boxes 同 ms 异 → 不得去重
    i += 1
    for _ in range(9):
        objs.append(_idle(i)); i += 1
    objs.append(frame(i, [])); i += 1                          # 空 boxes
    for si in range(n_shots):
        for _ in range(10):
            objs.append(_idle(i)); i += 1
        for ph in SHOT:
            if no_extension and ph in (E, F):                  # 伸臂不足：ext/set 帧肘角都不足
                ph = dict(hip_y=230.0, lean=0.0, thighR=3.0, kneeR=178.0, armR=30.0,
                          elbR=108.0 if ph is E else 110.0)
            objs.append(frame(i, [person(make_pose(**ph))])); i += 1
        if si == 0:                                            # 杂框干扰（主轨迹要选大人）
            objs[-3]["boxes"].append(stray_person())
            objs[-1]["boxes"].append(stray_person(box=(505.0, 105.0, 545.0, 145.0)))
    for _ in range(5):
        objs.append(_idle(i)); i += 1
    objs.append(frame(i, [])); i += 1                          # 空 boxes
    return objs


def write_jsonl(path, unique, dup=2):
    """每条唯一行写 1+dup 份完全相同行（板端 120 ms 快照口径）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for obj in unique:
            line = json.dumps(obj, ensure_ascii=False)
            for _ in range(dup + 1):
                fh.write(line + "\n")
    return path


def make_main(path, **kw):
    """3 次投篮主用例（含重复、ms-异行、空框、杂框）。"""
    return write_jsonl(path, unique_frames(**kw))


def _standing_only(n=40):
    objs, i = [], 0
    for _ in range(n):
        objs.append(_idle(i)); i += 1
    objs.append(frame(i, [])); i += 1
    for _ in range(5):
        objs.append(_idle(i)); i += 1
    return objs


def make_standing(path):
    """站立-only：应 NO_MOTION。"""
    return write_jsonl(path, _standing_only())


def make_no_extension(path):
    """蹲而不伸臂：应 no_extension 拒绝。"""
    return write_jsonl(path, unique_frames(n_shots=1, no_extension=True))


def make_sim_replay(path, n=6):
    objs = [frame(i, [person(make_pose())], dev="sim-replay", _seq=i, _src=f"f{i:06d}.rgb")
            for i in range(n)]
    return write_jsonl(path, objs, dup=0)


def make_garbage_v(path, n=40):
    """全部可见度 ×0.4（模拟修复前坏关键点）。"""
    objs = [frame(i, [person(make_pose(v=round(V * 0.4, 2)))]) for i in range(n)]
    return write_jsonl(path, objs)
