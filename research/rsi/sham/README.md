# SHAM

受 LYRIC 启发的接触感知全身物体操控研究。

**当前状态：** 项目初始化；尚未实现或验证研究方法，不是 LYRIC 官方实现。

## 初始目标

基于公开的 InterMimic 框架，独立实现并评估几何抓握奖励与接触阶段参考跟踪放松。

## 项目边界

- 新增研究代码、配置与结果仅放在 `research/rsi/sham/`。
- 不修改课程项目数据、划分或封存测试，不修改课程主线。
- 普通策略训练不自动称为 RSI；独立实现不代表已复现原论文结果。

## 参考

- [LYRIC 论文](https://arxiv.org/abs/2609.19688)
- [InterMimic 官方代码](https://github.com/Sirui-Xu/InterMimic)
