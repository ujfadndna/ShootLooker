"""投篮姿态指标内核（PC 侧参考实现）。

angles / events / ballistics 只做纯函数计算，指标"是什么、怎么验收"统一声明在 dictionary；
ingest / segment / session / replay 是围绕它的接入与分段层；agreement 是验收统计。
"""
