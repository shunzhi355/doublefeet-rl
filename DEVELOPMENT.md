# 开发与训练手册

所有命令均在 `doublefeet-rl` 根目录运行，默认使用 Linux shell；长命令写成单行便于复制。不要在原 `robot-lab` 的虚拟环境中混装两个项目。完整依赖环境由本目录的 `uv.lock` 管理。

新增跑道的生成、渲染及 `DoubleFeet-Track-Preview-v0` 查看命令见 [双足跑道场地](docs/TRACK.md)。站立/行走训练仍使用原有两个任务。

## 1. 准备环境

先确认 Python 3.12、glibc >= 2.35、NVIDIA GPU/驱动和足够的磁盘空间。依赖较大，首次安装需要网络。未安装 `uv` 时先按其官方安装说明配置；本项目不自动修改系统环境或升级 WSL。

```bash
uv sync --locked
uv run python -m tools.doctor
```

可选功能：

| 用途 | 命令 |
| --- | --- |
| 视频 | `uv sync --locked --extra video` |
| 浏览器可视化 | `uv sync --locked --extra viser` |
| 重新导入 URDF | `uv sync --locked --group assets` |

运行相应功能时也在 `uv run` 上带同样的 `--extra` / `--group`，避免同步时把可选依赖移除。例如 `uv run --extra video isaaclab play ...`。默认 dev 组提供 pytest、Ruff 和 Pyright。

确认任务入口已安装：

```bash
uv run python -c 'from importlib.metadata import entry_points; print([str(e) for e in entry_points(group="isaaclab.tasks")])'
```

输出应包含 `doublefeet_rl -> doublefeet_rl.tasks` 对应的入口。Isaac Lab CLI 会加载它，进而注册两个任务；不需要修改 Isaac Lab 源码。

## 2. 静态检查

```bash
uv run pytest -q
uv run ruff check src tools tests
uv run ruff format --check src tools tests
uv run python -m tools.check_usd
```

单元测试覆盖电机包络、角度映射、相位、历史布局、几何/惯性保留和资产重现性。未安装 Isaac Lab 时配置测试会明确跳过，不能据此宣称任务能运行。USD 检查需要依赖中的 `pxr`，会检查 11 个刚体、10 个关节、13 个碰撞形状、质量、角度限位、非固定基座和生成文件哈希。

## 3. 模型与零动作检查

工程已附 `robot.usd`，正常训练无需重新转换。如果修改模型，按 [模型文档](models/doublefeet/README.md) 重新生成并检查。

先用 4 个环境跑零动作：

```bash
uv run isaaclab zero_agent --task DoubleFeet-Stand-v0 --num_envs 4 --max_steps 800 --viz none physics=newton_mjwarp
```

零动作仍有 PD 控制，目标是关节零位，不是完全断电。此检查重点是能否创建机器人、读取接触、执行控制和重置，而非学习。

使用浏览器观察外观和接触：

```bash
uv run --extra viser isaaclab zero_agent --task DoubleFeet-Stand-v0 --num_envs 1 --max_steps 10000 --viz viser physics=newton_mjwarp
```

打开终端给出的可视化地址，确认脚底朝下、没有出生穿地、左右顺序正确、没有明显几何爆炸或关节反向。时间到即退出；需要时 Ctrl+C 停止。初始根高度约 0.18327 m，其中 2 mm 是落地间隙。不要误用机器人总高 0.217 m 作为基座高度。

## 4. 短训练验证

```bash
uv run python -m tools.smoke
```

脚本先检查 USD，再为站立和行走分别启动 4 个环境、2 次 PPO 迭代。单独检查行走：

```bash
uv run python -m tools.smoke --task DoubleFeet-Walk-v0
```

检查终端没有异常、NaN/Inf、维数错误或关节名称错误；确认日志和检查点生成。短训练不会产出可用步态，不要发送到硬件。

## 5. 站立训练

```bash
uv run isaaclab train --task DoubleFeet-Stand-v0 --rl_library rsl_rl --num_envs 256 --max_iterations 1500 --seed 43 --experiment_name doublefeet_stand --run_name baseline --viz none physics=newton_mjwarp
```

从本实验最近检查点继续：

```bash
uv run isaaclab train --task DoubleFeet-Stand-v0 --rl_library rsl_rl --num_envs 256 --max_iterations 500 --seed 43 --experiment_name doublefeet_stand --checkpoint latest --run_name continued --viz none physics=newton_mjwarp
```

`--checkpoint` 是当前原生接口，不使用旧版 `--resume` / `--load_run`。运行目录位于 `logs/rsl_rl/<experiment>/<timestamp>_<run_name>/`；从检查点加载会恢复模型以及该版本 runner 保存的训练状态，不是只复制 actor。

不以单个总奖励作为站稳标准：应观察多个回合是否接近 15 秒、是否频繁触发倾倒/过低/非足接触、是否靠撞关节限位维持姿态，以及脚是否持续滑动或抖动。先确认多次回放都能正常落地和保持支撑，再进入行走。

## 6. 行走训练

将下例占位路径替换为真实存在的站立检查点；不要把 `YOUR_RUN` 原样执行：

```bash
uv run isaaclab train --task DoubleFeet-Walk-v0 --rl_library rsl_rl --num_envs 256 --max_iterations 1500 --seed 43 --experiment_name doublefeet_walk --checkpoint logs/rsl_rl/doublefeet_stand/YOUR_RUN/model_1499.pt --run_name from_stand --viz none physics=newton_mjwarp
```

检查点编号以实际文件为准。也可以省去 `--checkpoint` 从头训练，但学习难度可能更高。站立到行走切换要使用明确文件路径，`latest` 的任务筛选不应拿来跨任务选择。

当前行走命令只含向前速度，不训练侧移、后退或主动转弯；偏航指令为零，奖励约束航向稳定。20% 的站立环境由原生命令管理器采样，具体比例存在有限样本波动。步态相位只用于观测和奖励，不是硬编码关节轨迹。

## 7. 回放、视频与导出

浏览器回放最近行走策略：

```bash
uv run --extra viser isaaclab play --task DoubleFeet-Walk-v0 --rl_library rsl_rl --experiment_name doublefeet_walk --checkpoint latest --num_envs 1 --viz viser physics=newton_mjwarp
```

录制约 20 秒（1000 个 50 Hz 步）的回放：

```bash
uv run --extra video isaaclab play --task DoubleFeet-Walk-v0 --rl_library rsl_rl --experiment_name doublefeet_walk --checkpoint latest --num_envs 1 --video --video_length 1000 --viz newton_gl physics=newton_mjwarp
```

视频需要可用的 OpenGL 渲染环境；这里显式使用 `newton_gl`，不能把默认视频录制与 `--viz none` 混用。录制失败与无渲染训练失败要分开诊断。原生回放会在检查点同级 `exported/` 中导出 `policy.pt` 和 `policy.onnx`。导出的网络不会包含关节限幅、步态时钟、传感器坐标变换和历史缓冲，详见 [控制接口](docs/CONTROL_INTERFACE.md)。

查看训练指标：

```bash
uv run tensorboard --logdir logs/rsl_rl
```

## 8. 优先调整哪些参数

| 症状/目标 | 先检查的位置 |
| --- | --- |
| 一出生就穿地或翻转 | 源模型轴向、`model.json`、`assets/robot.py`、碰撞体 |
| 高频抖动、持续力矩饱和 | `assets/robot.py` 的 PD 参数；`control.py` 的包络 |
| 角度变化过大 | `parameters.py` 的 `ACTION_SCALE`、URDF 限位 |
| 只站不走或频繁单脚摔倒 | 先验证站立，后检查 `tasks/mdp/gait.py` 的步频、支撑比例与抬脚高度 |
| 单脚/双脚滑行代替迈步 | 检查接触力、`support` / `slide` / `clearance` 奖励及碰撞近似 |
| 显存不足 | 降低 `--num_envs`，关闭可视化，检查其他 GPU 程序 |
| 找不到任务 | 确认在本工程 `uv sync --locked` 且入口已安装 |
| Linux wheel 安装失败 | 检查 glibc 和 Python 版本；当前 WSL 2.31 不能满足锁定依赖 |

每次仅改少量参数、保留独立 run 名称、记录失败原因。没有动力学回放前不增加速度、不引入复杂地形，不用扩大真实电机力矩来掩盖不稳定。

## 摄像头循线任务与工作站部署

新增 `DoubleFeet-LineFollow-v0`，不改变 `DoubleFeet-Walk-v0` 的纯直行任务含义。
工作站项目位于 `/home/up70/dog/doublefeet-rl`，使用自己的 `.venv`；不使用邻接项目的环境。
建议入口为 `uv run python -m tools.train_line --num-envs 32 --iterations 1500`，它先执行资产、摄像头与零动作动力学检查，再启动 PPO。
传感器参数、匀速目标、反射惯量假设及最新验证记录见 [LINE_FOLLOW.md](docs/LINE_FOLLOW.md)。

## 9. 打包

```bash
uv build
```

wheel 包含训练模块和运行模型；源码压缩包额外包含原始模型、工具、测试、锁文件与文档，解压后可按同样流程使用。包含规则由 `pyproject.toml` 的 `source-include` 指定，遵循 [uv 官方构建后端说明](https://docs.astral.sh/uv/configuration/build-backend/#file-inclusion-and-exclusion)。
