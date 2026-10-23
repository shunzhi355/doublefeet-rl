# 双足跑道场地

按用户提供的尺寸图生成，单位统一为米。场地已经加入 `doublefeet-rl`，不改变现有站立和慢速行走训练任务。

![跑道与真实比例双足模型](images/track_perspective.png)

这张图使用 MuJoCo 离屏 OpenGL，对实际 CAD 网格与场地几何进行**静态渲染**；没有推进物理仿真，也不是训练成功截图。场地参数与 USD 使用同一个几何生成器；灰蓝色背景地面仅用于离线展示，不属于训练场地。

## 尺寸与解释

| 项目 | 图示尺寸 | 工程值 |
| --- | --- | --- |
| 矩形场地 | 3660 × 2440 mm | 3.66 × 2.44 m |
| 两圆心间距/单段直道长 | 1220 mm | 1.22 m |
| 内边线圆弧半径 | R520 | 0.52 m |
| 中线圆弧半径 | R770 | 0.77 m |
| 外边线圆弧半径 | R1020 | 1.02 m |
| 跑道总宽 | 250 + 250 mm | 0.50 m |
| 中线到内/外边线 | 各 250 mm | 各 0.25 m |
| 外边线到矩形场地边界 | 200 mm | 0.20 m |
| 起终点线 | 左上直弯连接处 | x=-0.61 m，y=0.52～1.02 m |

这是“一条 500 mm 宽跑道＋赛道中线”，不是已经定义规则的两个独立赛道。中线一圈长约 **7.278 m**。矩形场地中心是世界局部原点，X 沿长边、Y 沿短边、Z 向上。

图中未给出以下信息，工程作了显式假设：

- 跑道与起终点线宽 **20 mm**，矩形边框线宽 **10 mm**，均可修改。
- 标注半径和间距按线的中心位置解释；考虑线宽后，黑色外边缘到板边实际净距略小于 200 mm。
- 板厚 **40 mm**，完全向下延伸；板面是 `z=0`。它是平地场景，不是有 40 mm 台阶的障碍跑道。
- 标线的几何高度仅为显示防闪烁偏移，**没有碰撞**，不会形成脚下台阶。
- 默认机器人在起点之后 150 mm：`(-0.46, 0.77, 0.18327281)` m，面向 +X。行进方向仅为展示约定，图片没有指定比赛方向。

![尺寸俯视图](images/track_plan.png)

## 生成的资产

```text
src/doublefeet_rl/assets/data/track/
  arena.usda     场地资产：白板、三个环形标线、矩形边框、起终点线
  scene.usda     组合查看场景：场地＋机器人＋灯光＋相机
  layout.json    参数、派生尺寸及假设记录
docs/images/
  track_plan.png / track_plan.svg   带尺寸的俯视图
  track_perspective.png             三维全景
  track_robot.png                   起点处机器人近景
  track_render.json                渲染方式、比例及零物理步数记录
```

`arena.usda` 不引用外部文件；`scene.usda` 使用项目内的相对引用，需保持 `track/` 与 `doublefeet/` 两个资产目录相邻。训练预览任务只加载场地资产，机器人仍通过原来的 ArticulationCfg 生成，避免重复生成第二台机器人。

场地只有 **1 个静态碰撞体 `BoardCollider`**。白色底板视觉网格与该碰撞体分开，避免 Newton 隐藏碰撞形状时把地板一并隐藏。其余 5 个标线/边框视觉网格不参与物理；没有围墙、栏杆、额外障碍或防跌落屏障。

## 在 Isaac Lab 中查看

先完成 [训练环境安装](../DEVELOPMENT.md)。新增任务：`DoubleFeet-Track-Preview-v0`。它采用零速度站立命令、固定起点、单个环境、全场相机，不加入循线或转弯控制。

浏览器可视化：

```bash
uv run --extra viser isaaclab zero_agent --task DoubleFeet-Track-Preview-v0 --num_envs 1 --max_steps 10000 --viz viser physics=newton_mjwarp
```

本地 OpenGL 可视化：

```bash
uv run isaaclab zero_agent --task DoubleFeet-Track-Preview-v0 --num_envs 1 --max_steps 10000 --viz newton_gl physics=newton_mjwarp
```

无窗口检查任务接入：

```bash
uv run isaaclab zero_agent --task DoubleFeet-Track-Preview-v0 --num_envs 1 --max_steps 800 --viz none physics=newton_mjwarp
```

零动作会保持关节零位目标，但不保证实际能稳定站住。图中的静态站姿不能代替这一检查。现有 WSL 的依赖限制仍然存在，本次未实际运行上述 Isaac Lab 命令。

## 重新生成与检查

在 `src/doublefeet_rl/arena.py` 修改 `TrackSpec`，再执行：

```bash
uv run python -m tools.prepare_track
uv run python -m tools.render_track
uv run pytest -q
```

`prepare_track` 生成后自动检查几何、元数据、底板碰撞顶面和组合场景机器人引用。不修改机器人模型，不需要重新执行 URDF 导入。

`render_track` 使用默认环境中的 NumPy、Matplotlib、Pillow、MuJoCo，不需要完整 Isaac Sim。三维渲染需要可用的 OpenGL 离屏上下文；无 OpenGL 的机器可以只生成尺寸图：

```bash
uv run python -m tools.render_track --plan-only
```

## 当前验证范围与后续工作

已验证图示尺寸、曲线半径、封闭网格拓扑、起点位置、板面高度、仅底板碰撞、USD 重新打开以及组合场景中的 11 个机器人刚体。已生成并人工查看全景、俯视图及近景；31 项轻量测试通过，3 项完整 Isaac Lab 依赖测试跳过。

未验证 Isaac Lab 场地中的首次落地、重复重置或动态站立。该场地**不会自动让策略认识黑线**：当前 actor 没有摄像头观测，也没有路径位置、路径切向、转弯命令生成、越界/圈数判定。若下一步要求沿跑道跑圈，需要另行增加路径跟随训练或导航控制，而不是仅换一张地图。

![起点处机器人近景](images/track_robot.png)
