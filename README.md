# doublefeet-rl

面向当前 `doublefeet` 双足机器人的独立强化学习工程。沿用旁边 `robot-lab` 的 Isaac Lab 3 / Newton MJWarp / RSL-RL 技术路线，但重新定义双足资产、10 电机控制、观测、步态和奖励，不依赖四足工程的 Python 包或模型。

已经提供原始 CAD 导出文件、可移植 URDF、已转换的 USD、训练配置、检查工具和测试。**这是一套待动力学验证与调参的训练基线，不是已经训练成功的站立/行走策略。** 本次验证范围见 [VALIDATION.md](VALIDATION.md)。

## 训练任务

| 任务 ID | 目标 | 初始设置 |
| --- | --- | --- |
| `DoubleFeet-Stand-v0` | 平地双脚支撑、保持姿态 | 速度指令为零，15 秒回合 |
| `DoubleFeet-Walk-v0` | 平地慢速向前、停车 | 前进 0.03–0.12 m/s，20% 站立指令，20 秒回合 |
| `DoubleFeet-LineFollow-v0` | RGB 识线、IMU 姿态反馈、绕跑道匀速行走 | 目标 0.06 m/s，32 环境，30 秒局部路段回合 |

建议先完成零动作检查，再验证两个任务的短训练，然后先站立、后行走。站立和行走任务共用网络结构与观测接口，可以从站立检查点继续训练行走；这不保证迁移后不会暂时退化。

另有独立场地预览任务 `DoubleFeet-Track-Preview-v0`：按给定尺寸图建立 **3.66 × 2.44 m** 跑道（直线段＋半圆弯道），包含内/中/外边线与起终点线。查看 [跑道场地说明与渲染图](docs/TRACK.md)。该任务不改变现有训练配置，也不等同于自动循线策略。

新增循线任务的传感器、输入边界、验证和启动方法见 [摄像头与 IMU 循线训练](docs/LINE_FOLLOW.md)。
已完成 GPU 短训练，并根据零动作测试补入待标定的电机等效转动惯量。**短训练跑通和零动作稳定都不代表已学会循线，更不代表可直接部署实机**。带检查的启动入口是 `uv run python -m tools.train_line`。

## 已适配的内容

- 11 个刚体、10 个主动关节：右腿 4、左腿 4、双臂各 1；没有四足闭环连杆。
- 保留 CAD 的质量、质心与惯性张量；运行时基座坐标重定位，不改变机器人实际几何。
- 左右脚各使用足底盒和脚踝外壳盒，其他部件使用凸包碰撞；启用非相邻部件自碰撞。
- LX824 显式 PD、近似力矩—转速包络、动作限幅和关节软限位。
- 双足交替相位、双支撑时间、抬脚高度目标、支撑与滑移约束、关节目标平滑。
- 策略输入每帧 44 维、5 帧历史共 220 维；输出 10 维动作。Critic 使用 47 维当前状态。
- 500 Hz 物理/电机计算、50 Hz 策略更新；默认 256 个并行环境。
- 原生 PPO 训练、检查点恢复、回放及 ONNX/TorchScript 导出。

## 环境要求

目标训练环境为 Linux、Python 3.12、可用的 NVIDIA CUDA GPU。当前依赖锁定为 Isaac Lab `3.0.0rc1`、Newton `1.5.0`、RSL-RL `5.4.1`、PyTorch `2.11.0`，不需要安装完整 Isaac Sim/Kit。

Linux 的 `glibc` 必须至少为 **2.35**，因为锁定的 `usd-exchange 2.3.0` 使用对应的 manylinux wheel。Ubuntu 22.04 或更新版本可满足这个 libc 条件，但仍须检查 GPU、驱动和其他依赖。当前机器已有 WSL 的 glibc 2.31 不满足要求；不要手工替换系统 libc，也不要把依赖安装失败当成机器人配置错误。

以下命令在项目根目录执行。建议在 Linux 文件系统中保存训练副本；如直接从 WSL 访问当前目录：

```bash
cd '/mnt/c/Users/user/Desktop/四足/控制/doublefeet-rl'
uv sync --locked
uv run python -m tools.doctor
```

`doctor` 通过只表示基本环境已就绪，不代表仿真或学习效果已经通过。完整操作见 [DEVELOPMENT.md](DEVELOPMENT.md)。

## 最短验证流程

先验证源模型、控制逻辑与 USD：

```bash
uv run pytest -q
uv run python -m tools.check_usd
```

验证原生任务加载、接触、重置与零动作运行：

```bash
uv run isaaclab zero_agent --task DoubleFeet-Stand-v0 --num_envs 4 --max_steps 800 --viz none physics=newton_mjwarp
```

再运行两个任务各 2 次 PPO 迭代的小测试：

```bash
uv run python -m tools.smoke
```

首次编译 GPU 内核可能较慢。短测试成功只证明相应代码路径可以运行，不证明机器人能站稳或走路。可视化检查、训练命令、续训与导出见下文档。

## 开始训练

只有上面的环境、资产和短训练检查通过后，再开始正式训练：

```bash
uv run isaaclab train --task DoubleFeet-Stand-v0 --rl_library rsl_rl --num_envs 256 --max_iterations 1500 --seed 43 --experiment_name doublefeet_stand --run_name baseline --viz none physics=newton_mjwarp
```

显存不足先将 `--num_envs` 降至 64 或 128。1500 只是初始迭代预算，不是成功保证。应查看回放与跌倒率，再决定是否进入行走。

## 目录

```text
models/doublefeet/source/          原始 URDF、STL、质量导出表与 ROS 包信息
src/doublefeet_rl/
  assets/data/doublefeet/          robot.urdf、robot.usd、model.json、STL
  assets/robot.py                 浮动基座与电机资产配置
  actuators/lx824.py              Isaac Lab 显式电机接口
  parameters.py                  关节顺序、动作尺度、频率与输入维数
  control.py                     纯 PyTorch 限幅和力矩计算
  observations.py                实机侧观测拼接/历史参考实现
  gait_math.py                   双足相位与摆动高度计算
  tasks/env_cfg.py                站立/行走环境、奖励、重置与终止
  tasks/ppo_cfg.py                RSL-RL PPO 网络及优化配置
  tasks/mdp/                     双足动作、步态指令与奖励实现
tools/                           模型生成、USD 检查、环境诊断、短训练
tests/                           轻量单元测试与可选 Isaac Lab 配置测试
pyproject.toml / uv.lock          外部任务入口及锁定依赖
```

## 需要知道的边界

1. 当前机构每条腿没有独立踝俯仰轴，不能直接套用常见六自由度人形腿的下蹲姿态；先从模型零位双脚平放开始。
2. 舵机最大力矩采用原 URDF 的 `1.6671305 N·m`，不是持续可用力矩；空载转速仍为 `5.235987756 rad/s`。没有悄悄把它改成 2/3。负载降速由近似包络表示，不能替代实测。
3. `Kp=8`、`Kd=0.15`、`armature=0.0002 kg·m²` 是待标定的仿真起点，不是 LX824 实测参数；供电、电流、温升、间隙、延迟尚未标定。
4. 提供平地站立/慢走和摄像头循线训练基线；未提供地形课程、跑跳、摔倒起身、通用导航、真实舵机驱动或 STM32 固件。
5. 原始 URDF 的角度限位被保留，实机仍需确认机械干涉、舵机方向、零位及实际可达角度。不能直接把初次训练结果发送给实机。

## 文档

- [开发与训练手册](DEVELOPMENT.md)：安装、检查、训练、回放、导出与常见问题。
- [控制与观测接口](docs/CONTROL_INTERFACE.md)：10 电机顺序、220 维观测布局、IMU 数据和部署边界。
- [模型来源与生成](models/doublefeet/README.md)：原始文件、基座坐标、碰撞近似、重新导出流程。
- [验证记录](VALIDATION.md)：本次实际完成的检查及未完成项。
- [双足跑道场地](docs/TRACK.md)：尺寸、USD、三维预览、加载与重新生成。
