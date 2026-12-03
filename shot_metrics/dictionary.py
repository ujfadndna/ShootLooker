# -*- coding: utf-8 -*-
"""指标字典（单一事实来源）：每个指标的定义、取值时刻、依赖关键点、单位、验收精度。

- 角度是解剖学关节角（伸直 = 180°），与 ISB 报告规范的习惯一致（Wu & Cavanagh 1995, J Biomech 28(10):1257）。
- `sigma_target` 是测量 1σ 的验收上限（单位同 `unit`），来源是 docs/research 的误差预算与文献效应量；
  达不到的指标降级：`research-now` 只出研究输出，不进教练界面。
- `tier` 三档（对当前板端口径：骨架 only、~2.7 FPS、320 输入）：
    v1-now       现有硬件上有望达标，进正式输出；
    research-now 误差预算表明难达标（出手帧未观测 / 腾空 0–1 帧 / 时序 ±1 帧），只做研究输出；
    nc-now       现在不可计算（无球关键点 / 无厘米标定），保留声明待升级。
- 点名用 `{side}` 占位（投篮侧 left/right）；`mid_hip` 等虚拟点由 angles.add_virtual 现算。

这里只有声明，没有计算。改字典要同步改 docs 的指标表（test_dictionary 会核对数量、唯一性与可解析性）。
"""
from dataclasses import dataclass
from typing import Sequence

# COCO-17 顺序（cocodataset.org 标注规范；本项目 v 是 sigmoid 置信度，阈值 0.5）
COCO17 = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
          "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle")
# 项目自定义关键点（COCO-17 没有：球、手、头顶、足尖；自训练模型时追加在 COCO17 之后）
EXTRA = ("ball", "right_hand", "left_hand", "head_top", "right_toe", "left_toe")
# 由上面两族现算的虚拟点（angles.add_virtual 追加在最后）
VIRTUAL = ("mid_hip", "mid_shoulder")
ALL_POINTS = COCO17 + EXTRA + VIRTUAL
INSTANTS = ("catch", "dip", "set_point", "release", "extension", "flight", "apex", "session")
FAMILIES = ("pose", "timing", "ball", "consistency")
TIERS = ("v1-now", "research-now", "nc-now")


@dataclass(frozen=True)
class MetricSpec:
    id: str
    family: str
    unit: str
    instant: str                 # 取值时刻，见 INSTANTS
    joints: Sequence[str]        # 依赖的点名，可含 {side}
    definition: str              # 教练和工程师都能读懂的一句话定义
    sigma_target: float          # 验收：测量 1σ 上限（unit 同字段）
    tier: str                    # v1-now / research-now / nc-now，见模块 docstring


_ELBOW = ("{side}_shoulder", "{side}_elbow", "{side}_wrist")
_KNEE = ("{side}_hip", "{side}_knee", "{side}_ankle")

METRICS = (
    # ---- pose：矢状面解剖学关节角（度），伸直 = 180；机位与出手方向垂直（矢状面正交视角）----
    MetricSpec("knee_dip_deg", "pose", "deg", "dip", _KNEE, "投篮侧膝关节在最低点（dip）的屈伸角", 2.0, "v1-now"),
    MetricSpec("hip_dip_deg", "pose", "deg", "dip", ("mid_shoulder", "{side}_hip", "{side}_knee"),
               "投篮侧髋关节在 dip 的屈伸角（躯干 vs 大腿）", 2.0, "v1-now"),
    MetricSpec("hip_drop_tl", "pose", "torso-len", "dip", ("mid_hip",),
               "髋部中点从站立基线到 dip 的竖直下沉量，按躯干长归一（免标定）", 0.05, "v1-now"),
    MetricSpec("elbow_set_deg", "pose", "deg", "set_point", _ELBOW, "投篮侧肘关节在出手准备点（肘屈最大）的角度", 3.0, "v1-now"),
    MetricSpec("shoulder_set_deg", "pose", "deg", "set_point", ("mid_hip", "{side}_shoulder", "{side}_elbow"),
               "投篮侧肩关节在 set point 的屈伸角（躯干 vs 上臂）", 3.0, "v1-now"),
    MetricSpec("trunk_lean_set_deg", "pose", "deg", "set_point", ("mid_hip", "mid_shoulder"),
               "set point 时躯干相对竖直的前倾角，向篮筐方向为正", 3.0, "v1-now"),
    MetricSpec("elbow_release_deg", "pose", "deg", "extension", _ELBOW,
               "伸展代理帧（出手帧未被观测，±1 帧）的肘关节伸直角：接近 180° 时对关键点噪声最敏感", 1.5, "research-now"),
    MetricSpec("hip_rise_tl", "pose", "torso-len", "apex", ("mid_hip",),
               "髋部中点从 dip 到腾空最高点的竖直上升量（躯干长）；腾空段只有 0–1 帧", 0.05, "research-now"),
    # ---- timing：帧间隔 > 伸臂阶段，时序量化到 1–2 帧（±370 ms）----
    MetricSpec("t_dip_to_release_ms", "timing", "ms", "release", (), "从 dip 到球离手的时长；不确定度 ±1 帧", 40.0, "research-now"),
    # ---- ball：由球心轨迹做弹道拟合得到（Noah 的 45/11/0 就是这一族）；当前骨架 only 不可计算 ----
    MetricSpec("ball_release_angle_deg", "ball", "deg", "release", ("ball", "{side}_wrist"),
               "出手仰角：离手后自由飞行段拟合出的初速度方向与水平的夹角", 2.0, "nc-now"),
    MetricSpec("ball_release_speed_mps", "ball", "m/s", "release", ("ball", "{side}_wrist"), "离手瞬间的球速", 0.2, "nc-now"),
    MetricSpec("ball_release_height_cm", "ball", "cm", "release", ("ball", "{side}_wrist"), "离手瞬间球心离地高度（需标定）", 3.0, "nc-now"),
    MetricSpec("ball_entry_angle_deg", "ball", "deg", "flight", ("ball",), "球下落穿过篮筐平面时速度方向与水平的夹角", 2.0, "nc-now"),
    MetricSpec("ball_depth_cm", "ball", "cm", "flight", ("ball",), "落点在篮心之后（过篮心向篮筐后沿）的深度（需篮筐标定）", 3.0, "nc-now"),
    MetricSpec("ball_left_right_cm", "ball", "cm", "flight", ("ball",), "落点相对篮心的左右偏差（需篮筐标定）", 3.0, "nc-now"),
    # ---- consistency：一次训练内的稳定性，教练最看重的一族 ----
    MetricSpec("sd_knee_dip_deg", "consistency", "deg", "session", _KNEE,
               "一次训练内 dip 膝角的标准差（越小越稳定）", 2.0, "v1-now"),
    MetricSpec("sd_hip_dip_deg", "consistency", "deg", "session", ("mid_shoulder", "{side}_hip", "{side}_knee"),
               "一次训练内 dip 髋角的标准差", 2.0, "v1-now"),
    MetricSpec("sd_hip_drop_tl", "consistency", "torso-len", "session", ("mid_hip",),
               "一次训练内髋部下沉量（躯干长）的标准差", 0.05, "v1-now"),
    MetricSpec("sd_elbow_set_deg", "consistency", "deg", "session", _ELBOW,
               "一次训练内 set point 肘角的标准差", 3.0, "v1-now"),
    MetricSpec("sd_shoulder_set_deg", "consistency", "deg", "session", ("mid_hip", "{side}_shoulder", "{side}_elbow"),
               "一次训练内 set point 肩角的标准差", 3.0, "v1-now"),
    MetricSpec("sd_trunk_lean_set_deg", "consistency", "deg", "session", ("mid_hip", "mid_shoulder"),
               "一次训练内 set point 躯干前倾角的标准差", 3.0, "v1-now"),
    MetricSpec("sd_ball_release_angle_deg", "consistency", "deg", "session", ("ball", "{side}_wrist"),
               "一次训练内出手仰角的标准差（越小越稳定）", 1.0, "nc-now"),
)


def resolve(joints, side):
    """把 {side} 占位替换成实际一侧。"""
    return tuple(j.replace("{side}", side) for j in joints)


def metric(metric_id):
    for m in METRICS:
        if m.id == metric_id:
            return m
    raise KeyError(metric_id)


def by_tier(tier):
    """按层级过滤指标 id 列表。"""
    return [m.id for m in METRICS if m.tier == tier]
