# 双足资产来源与生成

## 原始文件

`source/` 来自用户提供的 `C:\Users\user\Desktop\四足\控制\doublefeet_urdf\doublefeet`，保留 URDF、STL、CSV 和 package.xml。生成脚本不修改这些原始文件，也不依赖它们原来的绝对路径。原始 ROS launch/config 不是本工程的 Isaac Lab 训练运行依赖，未直接套用。

模型有 11 个刚体和 10 个 revolute 主动关节，质量约 `0.8626931773 kg`。质量、各部件质心和惯性张量使用 CAD 导出值；静态校验确认质量为正、惯性正定且满足主惯量三角条件，不代表实际装配质量已称量校准。

## 对运行资产做了哪些处理

1. 将 `package://doublefeet/...` 网格引用改为相对 `meshes/...`，复制对应 STL。
2. 将基座坐标原点平移到原 base_link 的质心 `(-0.004902287, -0.000125338, 0.18127281) m` 附近。同步调整基座 visual/collision/inertial 原点和直接相连关节原点；所有物理几何、其他连杆惯性及关节轴保持不变。
3. 将以数字开头的 CAD link 名转换为稳定 USD 名称，如 `1111Link -> right_foot`、`2111Link -> left_foot`。电机 `j1...j4` 名称和顺序不变，映射写入 `model.json`。
4. 每只脚由最底部顶点提取 110×74 mm 足底矩形，生成厚 5 mm 的足底盒，以及覆盖上部脚踝/舵机的盒子。其他 9 个刚体使用凸包碰撞。这是接触计算近似，并非精确三角网格碰撞。
5. USD 使用浮动基座、MuJoCo 物理变体、无内置关节 PD，控制交给项目中的显式电机。关闭直接关节连接的父子部件间碰撞，保留非相邻自碰撞。
6. 扁平化 USD 引用，使交付资产不依赖转换时的临时目录。把运行 URDF 与 metadata 的 SHA256 写入 USD，便于识别遗漏重新转换的情况。

零位足底到运行根坐标高度约 `0.18127281 m`；初始化再抬高 2 mm。模型总高约 `0.217 m`，不能用来替代根高度。两脚零位共面，经变换后每个原始 STL 顶点均保持原有几何位置关系。

原始网格不适合未经处理直接用封闭体积法重算惯性，因此本工程保留 CAD 惯性，而不是按三角网格重新估算。足底/外壳盒可能引入少量额外碰撞体积，凸包可能填满凹槽；需在动态回放中检查非相邻碰撞是否过于保守。

## 重新生成

只重新准备可移植 URDF 和元数据（仅需 NumPy）：

```bash
uv run python -m tools.prepare_model
```

完整更新 URDF、metadata 和 USD：

```bash
uv run --group assets python -m tools.prepare_usd
uv run python -m tools.check_usd
uv run pytest -q
```

已手动调整生成的 URDF，需要保留这些改动再转换时：

```bash
uv run --group assets python -m tools.prepare_usd --prepared-only
```

注意：常规生成会重建运行 URDF；持久修改应优先在源模型/生成器中实施。`--prepared-only` 不会自动重算 `model.json`，不得用于关节结构、坐标或质量变更后跳过元数据更新。

生成目录为 `src/doublefeet_rl/assets/data/doublefeet/`。仅运行 `prepare_model` 会使旧 USD 可能过期；`check_usd` 会按哈希拒绝这种不一致。训练直接使用 USD，不自动重新转换，所以开始训练前要主动运行检查。

## 修改后的核对

- 新增/删除关节：同时更新参数顺序、10 维动作/观测定义、生成器映射与相关测试。
- 修改机械限位或电机参数：同步源 URDF、代码中电机参数、生成资产与测试，不能只改单一文件。
- 修改足部结构：重新确认底面提取规则、碰撞盒、根高度和足底参考点，不能无条件沿用当前规则。
- 修改基座姿态或轴向：重新核对重力投影、前进方向、左右命名、姿态终止条件和奖励坐标系。
- 完成以上检查后，重新跑零动作和两个任务的短训练；再评估是否需要重新训练策略。
