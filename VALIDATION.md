# 本次交付验证记录

日期：2026-10-23。对象：新建的 `doublefeet-rl`，不修改原 `robot-lab` 工程或用户提供的模型目录。

## 工作站追加验证（最新）

已在 Ubuntu 22.04 / RTX 4080 工作站建立独立训练环境并运行 GPU 仿真。
完整测试 43 项通过；新增真实 RGB 摄像头循线、IMU 角速度与理想 AHRS 重力投影，保留 220 维 Actor 接口。
六个直道/弯道初始位置均通过识线检查；已查看原始直道与弯道相机 PNG。
原始无等效电机惯量的显式控制出现数值振荡，经隔离试验补入待标定的 `armature=0.0002 kg·m²`。
该设置在 150 步零动作试验中无跌倒/异常接触/丢线，最大关节速度约 0.050 rad/s。
修正后的正式配置通过 Ruff、43 项测试、零动作复验，以及 32 环境、10 次 PPO 更新的短训练；尚不能据此宣称稳定匀速绕圈。
详细配置、已知边界及训练入口见 [摄像头与 IMU 循线训练](docs/LINE_FOLLOW.md)。
以下章节保留最初 Windows 交付的历史验证范围，不代表工作站的最新状态。

## 初次 Windows 交付结论（历史记录）

工程文件、模型生成链路、纯计算控制/步态/历史逻辑与打包已完成检查。**没有在当前机器上完成 Isaac Lab 环境实例化、GPU 物理运行或 PPO 训练，不能宣称已经学会站立/行走。**

## 已执行

| 项目 | 结果与范围 |
| --- | --- |
| 轻量测试 | `22 passed, 2 skipped`；Python 3.11 / PyTorch 2.5.0 CPU 下执行，覆盖纯计算与模型测试；不等同于目标 Python 3.12 / PyTorch 2.11 环境测试 |
| 可选集成测试 | 2 项因未安装完整 Isaac Lab 而跳过：任务配置/默认物理参数、步态 reset 的索引兼容性 |
| Ruff | `check` 和 `format --check` 通过 |
| Python 3.12 语法 | 对 src、tools、tests 编译检查，无语法错误 |
| 依赖锁定 | `uv lock --check --python 3.12` 通过；锁文件包含 214 个解析包 |
| 官方 URDF→USD 转换 | 在隔离的 Python 3.12 环境使用 `isaacsim-asset-isolated 6.1.0.0` 成功生成 MuJoCo 物理变体的 USD |
| USD 重新打开 | 检查通过：11 刚体、10 revolute 关节、13 碰撞形状、Z 向上、米单位、浮动基座 |
| USD 质量/限位/指纹 | 总质量约 0.8626931813 kg；相对 URDF 的微小差异来自 USD 浮点存储；角度和生成文件哈希一致，无外部文件引用 |
| 源模型与运行模型 | 原始质量/惯性保留、重定位后的网格几何保持不变；两脚零位共面；足部代理覆盖原网格顶点；重新生成结果一致 |
| 默认姿态自碰撞静态检查 | 对准备后 URDF 的非相邻凸包做交集计算，未检出交集内接球半径 > 1 μm 的重叠；仅为全零关节姿态的几何检查，不是引擎接触验证 |
| 打包 | `uv build` 成功，wheel 包含 USD/URDF/metadata/网格及任务入口；源码包还包含原始模型、工具、测试与文档 |
| rc1 API 核对 | 对照下载的官方 wheel 源码核对显式执行器、观测历史、奖励字段、外部任务注册和 CLI；这不替代运行集成测试 |

USD 转换环境的 PhysX schema fallback 提示和零刚度提示未阻止 MuJoCo 变体生成；本项目目标后端是 Newton MJWarp，使用自定义显式电机，未验证 PhysX 后端。

## 当前机器的环境阻碍

- 已有 WSL Ubuntu 的 glibc 为 **2.31**；锁定 `usd-exchange 2.3.0` 的 Linux wheel 要求 **2.35+**。
- 现有 Windows 基础 Python 为 **3.11.0**，Torch 为 **2.5.0 CPU**，没有安装完整 Isaac Lab / Newton / RSL-RL 目标环境。
- 检出 NVIDIA GeForce RTX 4060，但“GPU 存在”不代表当前 Python 可以进行 CUDA 训练；当前基础 Python 的 `torch.cuda.is_available()` 为 False。
- 为资产转换使用了临时隔离环境，没有升级系统、替换 libc 或在原工程中安装训练依赖。

因此本次没有启动正式训练，没有生成训练结果、策略检查点或策略 ONNX。交付的 `robot.usd` 是机器人模型，不是策略文件。

## 配好环境后必须补跑

```bash
uv sync --locked
uv run python -m tools.doctor
uv run pytest -q
uv run python -m tools.check_usd
uv run isaaclab zero_agent --task DoubleFeet-Stand-v0 --num_envs 4 --max_steps 800 --viz none physics=newton_mjwarp
uv run python -m tools.smoke
```

还应进行可视化检查：初始落地、足底接触、关节方向、非相邻碰撞以及跌倒重置。之后才开始长时间训练。详细操作见 [DEVELOPMENT.md](DEVELOPMENT.md)。

## 还不能据此保证的事项

PD 稳定性、足部碰撞近似精度、可学习性和奖励平衡、学习收敛时间、真实舵机温升/连续力矩/转速、IMU 与舵机延迟、实际关节安全范围、仿真到实机迁移，以及 STM32 部署。均需要后续仿真或硬件测量验证。

## 2026-10-23 追加：双足跑道与离线渲染

- 新增独立场地预览任务，不改动原 Stand/Walk 的环境配置；场地 3.66×2.44 m，半径 0.52/0.77/1.02 m，直道 1.22 m。
- 轻量测试更新为 **31 passed, 3 skipped**。新增几何/拓扑/尺寸检查通过；新增完整 Isaac Lab 预览配置与 play_mode 测试因依赖未安装而跳过。
- 场地 USD 实际重新打开检查：6 个视觉网格、1 个静态底板碰撞体、所有标线无碰撞；组合场景相对引用可解析到 11 个机器人刚体。
- 使用隔离 Python 3.12 中的 MuJoCo 3.11.0 离屏 OpenGL，按实际 STL 几何生成全景和近景；Matplotlib 输出 PNG/SVG 尺寸俯视图。三张图均经过查看，机器人比例为 1:1。
- **渲染过程中物理步数为零**，未运行 Isaac Lab 场地任务或 PPO。渲染成功不解除前文的 WSL glibc 环境限制，不证明动态站立或自主跑圈。
- 明确记录图中未给出的线宽、板厚及朝向假设，详见 [场地文档](docs/TRACK.md)。
