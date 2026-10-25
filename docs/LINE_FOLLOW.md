# 摄像头与 IMU 循线训练

## 当前交付：base中心增加1kg（2026-10-25）

第29轮10687完成训练适应，第30次冻结稳定性验收全部通过；本次仿真任务结束，不再追加训练。
原始base为0.2972317934kg，带载base为1.2972317934kg，运行时整机质量约1.8626931906kg。
负载固定在原base质心[0,0,0]，按集中质量处理、附加自身转动惯量为0；这不是有限尺寸物品的实测惯量。

| 最终测试 | 起点/工况通过数 | 每次时长 | 结果 |
| --- | --- | --- | --- |
| 常规3201–3208 | 64/64 | 150秒 | 全部完整圈；最差偏航RMSE 0.050470rad/s |
| 长程3211 | 8/8 | 600秒 | 每台连续5圈；原要求至少4圈 |
| 初始偏差3201/3202 | 16/16 | 150秒 | 横向/航向初始扰动加倍，全部通过 |
| actor观测噪声3201/3202 | 16/16 | 150秒 | 噪声幅度加倍，最差偏航RMSE 0.057716rad/s，低于原0.06 |

压力组复用常规种子作对照，不把104次工况视为104个独立随机样本。
全部仅计首回合，正式评估开启actor观测噪声、不记录额外camera-trace；没有降低原门槛或增加电机能力。
常规64个起点均速0.061839–0.062153m/s，最差横向均值1.7089cm/P95为4.0227cm。
长程最差偏航RMSE 0.048772rad/s、最差横向均值1.5856cm；足底离地、相位接触、滑移、动作限幅与目标限速也全部通过。
此前第29轮正式开发评估152/152通过：固定命令96、正常循线40、已知双倍噪声回归16。
第28轮88/104、双倍噪声0/16仍保留为历史失败，不被新结果覆盖。

选定权重：`outputs/payload30_delivery_20261025/model_candidate.pt`，SHA256：
`ca64d72ea995f95d5dc40f9b1bb3794f9910f31d624a033cabd7b7eecc03a8cb`。
带载资产：同目录`payload.usd`，SHA256：
`c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c`。
必须使用manifest中完整覆盖参数；裸跑默认任务不会自动变成这一载荷/视觉/控制组合。

最终150秒视频：`outputs/payload30_delivery_20261025/replay/replay.mp4`，H.264、640×480、25fps、3750帧、无终止。
完整解码通过；抽查20.04/60.04/60.44/60.84/100.04/140.04/149.64秒外部帧，直道/弯道保持站立，
相邻帧可见两脚交替位置，仍是低抬脚步态，未见明显倒地或几何爆炸。未逐帧完整主观观看。
回放关闭actor噪声，仅作画面审查，不替代上述带噪声数值测试。

```bash
cd /home/up70/dog/doublefeet-rl
xdg-open outputs/payload30_delivery_20261025/replay/replay.mp4
```

第30次审查包`outputs/payload30_review_20261025.tar.gz`：799文件、30,477,331字节，SHA256：
`44b8aac89d7f028bf9192dfc01b9f350842cd50e01700ca7c39328b25c2ea425`。
已在本机校验并无覆盖解包（796新文件、3个相同既有文件），77份源码和13份报告独立复核104/104一致。
运行前后195个分发包版本、Python、平台/libc、USD、GPU驱动、ffmpeg和使用资产均一致；最终Ruff及235项测试通过。
单份原始JSON的`accepted`以及manifest的`automatically_promoted`仍保持原设计值，不篡改历史文件；
独立的仿真审查结论在`outputs/payload_delivery_review_20261025.json`，`hardware_qualified=false`。

完整交付包`outputs/delivery_base1kg_20261025.tar.gz`包含源码、原始/转换资产、锁定依赖、说明、
29/30次权重/参数/报告/回放及逐文件SHA清单`DELIVERY_MANIFEST.json`。
在新的空目录解压后，按README安装Linux/Python3.12环境，并使用下文“第30次记录的安全复现方法”。
历史manifest中的绝对路径是来源记录；复现脚本改用包内权重和payload副本，不修改历史报告。
这不是OpenMV/STM32固件交付；实机物品惯量、摩擦、供电/温升、舵机方向/零位、相机标定及AHRS延迟漂移仍待验证。

## 原质量模型与后续开发历史

当前优化采用v2命令缩放任务、每物理步目标滤波和真实足底离地指标，完整记录见
[训练迭代记录](TRAINING_ITERATIONS.md)，接口版本见[控制接口](CONTROL_INTERFACE.md)。
第21轮最终检查点7692通过固定直行/左右转弯的48个带噪声测试，另48个新种子留出测试也全部通过。
冻结模型与视觉参数后，种子1601/1602/1702各8环境、150秒，24/24满足逐起点完整圈数值门槛；
没有跌倒、丢线、越界或重置后拼接。连续150秒MP4已生成；2026-10-25用户反馈目前步态可以，
后续重点是稳定性验证。这不代表实机可用。
模型必须同时恢复其步频、命令缩放、滤波设置和实验覆盖参数，不能只套用下文v0启动示例。

| 独立完整圈种子 | 完成/总数 | 速度均值 m/s | 速度RMSE m/s | 横向误差均值/P95 m |
| --- | --- | --- | --- | --- |
| 1601 | 8/8 | 0.059850 | 0.010113 | 0.024304 / 0.056914 |
| 1602 | 8/8 | 0.059881 | 0.009896 | 0.023958 / 0.056322 |
| 1702（新增对照） | 8/8 | 0.059914 | 0.010065 | 0.024979 / 0.056630 |

前两组每个起点沿中线展开进度8.84–8.90m，第三组也全部超过7.278m一圈；三组最差单起点横向均值2.693cm、P95为6.069cm。
总体原始动作限幅约0.57%，最差单起点/单关节4.30%，目标变化率门槛通过。
髋/膝角度标准差约8.6–12.7°、踝约5.1–5.5°，不再主要依赖少数关节卡限前进。
尚有约6°的机身滚转95分位，右脚摆动期最低角点平均离地仅2.6–2.7mm；仍是低抬脚步态。
碰撞时实际关节瞬时速度最高约5.74rad/s；2rad/s是目标变化率限制，不是实际转速硬上限。
真实舵机、等效惯量、足底摩擦、相机外参和AHRS偏置/延迟未完成硬件标定。

2026-10-24续做第22轮8mm抬脚目标对照：8291在48个选择组及48个独立步态测试均通过，
seed1701完整圈8/8通过，但seed1702有一个起点在34.14秒越界，长程仅15/16通过，因此未采用。
第21轮7692在同seed1702仍8/8通过。带图像记录的22轮45秒诊断没有重现越界，不能用成功重跑覆盖失败，
目前没有足够证据确认具体识线失效原因；未据此修改视觉控制或放宽阈值。
新增对照报告位于 `outputs/iterations/iter22_clearance8mm/baseline21_lap150_1702.json`。
推荐权重仍为下文的7692、抬脚输入仍为原6mm；不能把22轮8mm参数套到稳定版后声称保持同样验收结论。

### 第23轮：base中心附加1kg（2026-10-25，尚未整体通过）

以下是不同质量的独立工况，不沿用原质量模型104/104的稳定性结论。
base约0.29723→1.29723kg，整机约0.86269→1.86269kg；负载固定于原base质心[0,0,0]。
暂无物品尺寸，因此只按集中质量近似，其自身转动惯量取0；这不等于已完成实机质量/惯量标定。
独立USD为`outputs/payload_inputs_20261025/base_plus1kg.usd`，原资产、碰撞、控制器与电机限制均未改。

从21轮7692进行600次更新、256环境、seed68的单批适应，02:24:50结束；断线期间后台继续，未重复启动。
新模型为`logs/rsl_rl/doublefeet_smooth/2026-10-25_02-03-30_iter23_base_payload1kg_20261025_020327/model_8291.pt`，
SHA256为`603598e09f71ed907487922bc9fb4e7b289e10359719eda98825088a38b2aaa6`。
这不是第22轮同编号的模型。评估开启actor观测噪声、采用确定性策略，只计首回合，原验收门槛不变。

| 测试 | 旧策略带1kg | 重训后带1kg |
| --- | --- | --- |
| 相同起点直行/左转/右转，30秒 | 0/48通过，48/48存活 | 43/48通过，48/48存活 |
| 新增步态起点，30秒 | 未测 | 37/48通过，48/48存活 |
| 相同起点循线，150秒 | 0/8通过；4次越界，均未整圈 | 8/8通过整圈 |
| 新增循线起点，150秒 | 未测 | 15/16通过整圈；1次丢线 |

配对循线seed2011：均速0.041369→0.062648m/s，速度RMSE=0.037426→0.008254m/s，
横向均值0.049447→0.023180m、P95=0.130912→0.056735m，偏航RMSE=0.209289→0.052606rad/s。
旧策略失败回合的指标截断在失败前，因此前后总体均值的时间窗口不同；通过数仍按完整首回合判定。
带载训练明显改善速度跟踪和动作限幅，但整体结果仍为未通过：

- 96个步态起点中16个偏航RMSE超过原0.06rad/s门槛；其中13个为+0.08rad/s左转工况，
  2个直行、1个右转。最大0.070876rad/s，不能因混合总体均值较低而忽略单起点失败。
- 2112组6号环境在94.86秒因`line_lost`终止，仅前进5.763m，未完成7.278m一圈。
  不是倾倒或越界终止。没有该失败回合的完整相机序列，不能仅凭报告断言是步态还是视觉识线导致。
- 通过的23个循线起点各完成1整圈；尚未做该载荷下600秒、摩擦、推搡或AHRS延迟等稳定性矩阵。

前后30秒MP4（固定2201起点、无actor观测噪声）均750帧、25fps，完整解码检查通过，回放无终止。
已抽查10.04、20.04、29.64秒外部视角，不把短视频或抽帧检查替代150秒带噪声评估。
本机可直接打开`outputs/payload23_20261025/before_replay/replay.mp4`与`after_replay/replay.mp4`；
工作站桌面终端可运行：

```bash
cd /home/up70/dog/doublefeet-rl
xdg-open outputs/payload23_20261025/after_replay/replay.mp4
```

完整审查包`outputs/payload23_review_20261025.tar.gz`为17,728,949字节、354文件，SHA256：
`29e66b8f64978a021191f35d05cdaca633b7738a03e908f745108d4c4a3334d5`。
含前后权重、载荷资产/预检、13份正式报告、训练日志/配置/事件及两段视频，已在本机无覆盖解包，
核对74个源码快照哈希，并重新计算各起点原验收门槛。原权重、机器人及场地资产哈希未变。
下一步应针对偏航波动和失败的丢线场景分别诊断；此次未追加训练、未改变阈值、未自动推广为稳定版。

### 第24轮与视觉单项修正（2026-10-25 13:28，带载整体仍未通过）

在23轮基础上只将yaw_error权重-1改为-2、训练600次更新，得到独立目录的8890。
96个固定命令起点均存活且偏航RMSE低于0.06rad/s，但只有49/96全部通过；
47次失败均为单关节原始动作限幅超标，尤其+0.08rad/s左转，不能把它混称电机力矩饱和。
循线2011/2112/2411/2412共31/32通过，2411的7号机器人在6.78秒丢线。
该模型与全部报告/视频保存在`outputs/payload24_20261025/`，没有替换稳定版。

相同20秒诊断准确复现启动丢线，RGB序列显示远ROI在起终点横线处误关联，
而近、中ROI仍追踪目标线，随后错误转向使近、中ROI移出画面。
新增`env.commands.base_velocity.tracker_far_consistency_gate=0.35`可选修正：
当前近、中ROI均有效时，用两点外推限制远ROI候选；缺少锚点则保持原时间关联。
只读RGB和既有AHRS，不使用地图/真实位置；默认None保留旧版本行为。

保持8890权重、动作代价、控制器、物理参数和验收门槛不变，仅启用此选项，
2411/2112/2011各8起点、150秒、actor噪声开启，24/24通过。
这些全是回归种子，不冒充独立留出；该对照不解决固定命令动作限幅，也不是完整交付验收。
记录位于`outputs/payload24_vision_guard035_20261025/`。
后续`tools.refine_payload`支持显式`--overflow-weight`、`--extra-line-seeds`和`--camera-trace`，
用于针对已知问题继续有界训练并保留失败图像证据；尚需新留出测试与带载冻结稳定性矩阵。

### 第25轮：动作余量改善，仍有一个偏航超标起点（2026-10-25 13:57）

从24轮继续600次更新，只把action_overflow权重-100改为-200，保留yaw=-2、margin=.8。
循线采用已单独验证的远ROI一致性修正，原物理/控制/验收门槛不变。
正式固定命令回归48/48与新留出48/48全部通过；最差偏航RMSE=0.047150rad/s，
最差单起点/单关节动作限幅比例6.2759%，低于原10%门槛。
150秒循线2011/2112/2411/2511/2512分别8/8、7/8、8/8、8/8、8/8，合计39/40。
全部40个首回合完成，无丢线/越界/摔倒；2112的6号偏航RMSE=0.060280rad/s，
略超0.06门槛，保留失败，不能视为完成带载交付。

检查点为`logs/rsl_rl/doublefeet_smooth/2026-10-25_13-30-03_iter25_payload_headroom200_20261025_132958/model_9489.pt`，
SHA256=`b61e32a3ed70cdfb3473f443c437b5599664aadf574243eee4cc1627a11d8415`。
完整报告、相机诊断与30秒视频在`outputs/payload25_20261025/`。
下一轮计划只将yaw_error权重提高到-2.5，使用新留出2600种子块，继续保留2112/2411等已知失败回归。
带载104次冻结稳定性测试尚未运行；下节104/104仅指原质量模型。

### 第26轮与第27次视觉组合验证（2026-10-25 14:53，正式测试完成）

26轮将yaw_error=-2.5、其他设置保持，600次更新后固定命令96/96通过。
完整圈39/40通过：偏航总体改善到约0.052–0.054rad/s，但2112的3号在22.14秒丢线。
这不是25轮2112的6号轻微超标；相机记录明确显示中ROI在横线交叉处跟错分支，随后影响远ROI。
模型10088位于`logs/rsl_rl/doublefeet_smooth/2026-10-25_13-59-22_iter26_payload_yaw25_20261025_135918/`，
SHA256=`a6070c7d3a703899865f31a98209b039c586ff79c9a571d1bb783b79754cbc9a`，原失败完整保存在26轮归档。

新增可选`env.commands.base_velocity.tracker_direction_filter=True`，在选择线段前检查上下邻近行的延续方向：
近/中ROI允许|dx/dy|<=1.25、远ROI允许2.0（160x120基准，并按宽高比缩放），还要求两侧证据足够接近。
默认False保留旧行为；它不使用地图/位置，不修改丢线计时或验收门槛。
原相同起点30秒诊断8/8通过，600条相机记录无累计丢线，但不足150秒且没有完整圈，不能算验收。
本地198通过/19跳过、工作站217通过，关闭新选项的56帧精确对照也通过。

第27次组合验证在`outputs/payload27_20261025/`完成：同一10088权重、updates=0，
固定命令回归48/48、新留出48/48，完整圈回归2011/2112/2411各8/8、新留出2711/2712各8/8。
40个整圈起点均速0.060773–0.061127m/s，最差偏航RMSE=0.056085rad/s，
最差横向误差均值0.021073m、P95=0.047649m；没有放宽原验收门槛。
30秒回放已生成，冻结文件未变；回放审查和归档复核之后，
继续无额外相机快照的2112/2411复查及新3100种子块的104次冻结稳定性矩阵。
15:01两组无camera-trace复查已16/16通过；原27轮11份报告也已本机独立复算136/136一致。
最终104次矩阵已于15:02启动，输出`outputs/payload28_delivery_20261025/`，两组并行、无camera-trace、updates=0；
已于15:33完整结束，但未通过全部门槛，当前尚未完成交付。

15:27已发现明确未达标项：常规64/64、初始偏差16/16通过，但双倍策略观测噪声3101组0/8通过，
8台都走完150秒且完成一圈，唯一失败为偏航RMSE=0.061658–0.065155rad/s（原门槛0.06）。
15:33全部结果：常规64/64、初始偏差16/16、600秒长程8/8且每台完成5圈；双倍噪声两组0/16，
逐起点偏航RMSE范围0.061354–0.065155rad/s，其余门槛均通过，所有104起点均完成规定时长。
总计88/104，保留全部失败。150秒回放3750帧、无终止；它不能替代未通过的噪声压力测试。
第28轮13份报告已本机独立重算，结果一致。第29轮于15:38启动，训练actor噪声提高到2倍，
其余因素不变；600次更新后检查正常命令96、正常循线40、已知双倍噪声回归16。
600次更新已完成，新模型10687；16:18时正常命令96/96、前两组正常循线16/16通过，其余评估仍运行。
训练器附带seed172短测16/16通过，但该短测关闭观测噪声，不作为抗噪证据；正式152次评估均开启对应噪声。
16:48第29轮完整结果152/152通过，正常循线40个最差偏航RMSE=0.049742rad/s；
双倍噪声16个最差0.057310，两个组总体0.055882/0.055635，均低于原0.06门槛。
13份报告及77份源码已本机独立核验；第28轮失败不被覆盖。第30次全新3200块的104次稳定性验证
于16:51启动，输出`outputs/payload30_delivery_20261025/`，同一10687权重、无训练更新、无camera-trace。
启动时GPU仍共享其他工程训练，使用jobs=1顺序评估，没有停止其他工程；完整结果现已见本文开头。

### 第30次记录的安全复现方法（已完成验收）

以下在Linux工作站本工程根目录执行，仅校验并打印命令，默认不再启动GPU任务。
当前批次已整体通过并归档；确认GPU资源足够后，可把`dry_run=True`改为`False`执行，不要停止其他工程的任务。
`mode="evaluate"`重测指定案例；改为`"replay"`录制150秒外部视角。
复测原种子是重复验证，不是新的独立留出；回放关闭actor观测噪声，不替代带噪声评估。
脚本从manifest读取完整参数，并明确使用归档的带1kg载荷USD和10687权重，不依赖`latest`。
源码校验失败时，应在独立副本恢复对应`source.zip`后再运行，不要直接覆盖正在修改的工作区。

```bash
cd /home/up70/dog/doublefeet-rl
.venv/bin/python - <<'PY'
import hashlib
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

mode = "evaluate"  # evaluate or replay
case_name = "nominal_3201"  # also: long_3211, initial_offset_3201, observation_noise2x_3201
dry_run = True
root = Path.cwd().resolve()
p = root / "outputs/payload30_delivery_20261025"
m = json.loads((p / "manifest.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
for name, digest in m["source_hashes"].items():
    assert sha(root / name) == digest, "Source mismatch: " + name
checkpoint = p / "model_candidate.pt"
usd = p / "payload.usd"
assert sha(checkpoint) == m["candidate_sha256"]
assert sha(usd) == m["payload"]["payload_sha256"]
assert m["payload"]["added_mass_kg"] == 1.0
assert mode in ("evaluate", "replay")
case = next(c for c in m["cases"] if c["name"] == case_name)
if mode == "replay":
    case = next(c for c in m["cases"] if c["group"] == "nominal")
prefix = "env.scene.robot.spawn.usd_path="
assert sum(s.startswith(prefix) for s in case["overrides"]) == 1
overrides = [prefix + str(usd) if s.startswith(prefix) else s for s in case["overrides"]]
stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
output = root / "outputs" / ("manual_payload_" + mode + "_" + stamp)
command = [sys.executable, "-m", "tools.render_policy" if mode == "replay" else "tools.evaluate_policy",
           "--task", case["task"], "--checkpoint", str(checkpoint)]
if mode == "replay":
    command += ["--seconds", "150", "--seed", "3221", "--format", "mp4", "--view", "whole"]
else:
    output = output.with_suffix(".json")
    command += ["--seconds", str(case["seconds"]), "--seed", str(case["seed"]),
                "--num-envs", str(case["num_envs"]), "--observation-noise"]
command += ["--output", str(output)]
for value in overrides:
    command += ["--override", value]
assert not output.exists()
print("Verified checkpoint:", m["candidate_sha256"])
print("Loaded base kg:", m["payload"]["loaded_base_mass_kg"])
print(shlex.join(command))
if not dry_run:
    assert m["status"] == "awaiting_review" and m["all_final_numeric_pass"]
    subprocess.run(command, cwd=root, check=True)
PY
```

`long_3211`重测600秒时还必须检查每个环境`full_laps>=4`；
单个JSON的`numeric_gate_pass`不包含额外的4圈要求，不能只看该布尔值。
原批次的长程要求由`tools.refine_payload.assess()`检查，`manifest.results`包含这一附加门槛。
这是训练工程的仿真验证，不是OpenMV/STM32固件或实机部署合格证明。

### 2026-10-25 原质量模型冻结稳定性验证（104/104通过）

保持第21轮7692权重、1Hz步频、6mm抬脚目标和既定视觉参数不变，不续训。
新增 `tools.validate_stability` 调用已有首回合评估器，校验检查点SHA256、保存源码/命令/配置快照，
逐起点判定并保留失败。用户反馈记录不修改历史不可变审查包。

| 组别 | 种子/起点 | 单次时长 | 相比冻结版的变化 | 结果 |
| --- | --- | --- | --- | --- |
| 新常规起点 | 1901–1908，共64个 | 150秒 | 无，actor观测噪声开启 | 64/64，各1整圈 |
| 长时间 | 1911，共8个 | 600秒 | 无，额外要求每个起点连续完成至少4圈 | 8/8，各4整圈 |
| 初始偏差 | 1901/1902，共16个 | 150秒 | 横向±1.5→±3cm，航向±0.08→±0.16rad | 16/16，各1整圈 |
| actor噪声 | 1901/1902，共16个 | 150秒 | 角速度、重力投影、关节位置/速度的均匀噪声幅度加倍 | 16/16，各1整圈 |
| 低摩擦（暂缓） | 计划1901/1902，共16个 | 150秒 | 机器人mu及独立场地副本都设0.6，原场地不改；实际接触生效仍待确认 | 未运行，不计入104 |

初始偏差和actor噪声两类压力测试各只改变一类条件，复用常规组种子作对照，不能把它们当成额外独立随机样本。
保持原速度、横向偏差、限幅、足底接触和滑动门槛；长时间组必须首回合600秒且至少4圈，
不能用重置后拼接或原来仅一圈的门槛冒充通过。
actor噪声不是视觉层AHRS偏置/延迟/漂移；此次也没有覆盖推搡、起伏地形、质量和相机标定误差。
摩擦配置必须在工作站确认原生后端实际生效后，才能作为摩擦稳定性证据。

截至00:44（北京时间），本地139测试通过、17项因缺少Isaac Lab/USD跳过，Ruff和diff检查通过；
验证入口和测试已同步，工作站156测试通过、50条上游弃用警告，原生配置审查通过。
初始偏差字典曾被解析成字符串，在批次启动前修正并加了原生测试。
原生Newton只使用单个mu、忽略dynamic_friction_range；MJWarp相同优先级取接触双方较大mu。
0.5秒零动作实测名义接触包含0.8和1.0，并非预先假设的统一1.0，具体形状映射待继续核对。
原始失败的材质检查保存在outputs/stability_material_nominal25.json；这不是策略行走失败。
低摩擦组暂不启动，不能把只修改配置或生成USD副本算作实际低摩擦验收。
本批于北京时间01:07:33开始，01:35:05完成。中途01:30左右SSH再次断开，01:34后恢复；
后台评估继续完成，未重复启动，也没有因断网改变模型、控制参数或验收阈值。
最终`summary.json`的`all_requested_cases_pass`与`checkpoint_and_source_unchanged`均为true；
104个首回合全部存活至要求时长，且满足原逐起点速度、循线、动作、足底接触与滑移门槛。

下表均为逐起点统计；横向P95列取各起点P95中的最大值，不是总体混合P95：

| 工况 | 单起点速度范围 m/s | 最大速度RMSE m/s | 最大横向均值 m | 最大横向P95 m |
| --- | --- | --- | --- | --- |
| 常规 | 0.059739–0.060042 | 0.010724 | 0.026671 | 0.060555 |
| 连续600秒 | 0.059824–0.059880 | 0.010268 | 0.023672 | 0.055746 |
| 初始偏差加倍 | 0.059765–0.060009 | 0.010618 | 0.027874 | 0.062460 |
| actor噪声加倍 | 0.059460–0.059682 | 0.011875 | 0.025218 | 0.058369 |

长时间组各起点连续展开进度35.584–35.654m，无重置拼接。整个批次单起点原始动作限幅最高0.7208%，
最差单关节4.3893%，所有目标变化率门槛通过；单脚接触参考点滑移最高0.006671m/s。
最低单脚摆动离地比例0.608157，最低单脚摆动期平均最低角点离地约2.35mm，仍是低抬脚步态；
各报告机身滚转P95约5.88–5.97°。这些数值通过不等于物理硬件标定完成。
初始偏差组的横向均值更接近原3cm门槛，不能外推为可承受任意更大初始偏差。
噪声加倍后速度RMSE上升，不能因为部分横向指标下降就宣称加噪声改善稳定性。

本机与工作站均保留`outputs/stability21_20261025/`的13组报告/状态/日志、配置审查、manifest及source.zip。
完整审查包为`outputs/stability21_review_20261025.tar.gz`，383,629字节、49个文件，SHA256：
`027924af40a6fbd18eb5c38575f5cbb024f2718da80dbdc94528e494fcb87c2c`。
已下载校验、无覆盖解包，核对快照71个文件哈希，并在本地逐报告重新判定，仍为104/104通过。
归档还包含原生预检/材质检查日志；不重复打包大资产或7692权重，后者仍使用已校验的第21轮归档。
机器人USD及原场地USD也在批次结束后再次核对哈希，保持不变。
没有重新训练、没有切换第22轮、没有操作真机；当前结论仅适用于本次冻结仿真条件。
材质诊断工具的最后一项本地修订尚未同步或执行；这不影响已明确排除摩擦组的本批测试。

需要再次审查时使用新目录（此前config/config2目录已存在）：

```bash
cd /home/up70/dog/doublefeet-rl
.venv/bin/python -m tools.validate_stability --audit-only \
  --groups nominal long initial_offset observation_noise2x \
  --output outputs/stability21_config_review_new
```

如需另行复测，使用新目录并先核实GPU余量；低摩擦另行验证，不能混入本批结论。

```bash
.venv/bin/python -m tools.validate_stability --jobs 2 \
  --groups nominal long initial_offset observation_noise2x \
  --output outputs/stability21_repeat_new
```

结果保存在每组JSON、`.status.json`、日志和最终`summary.json`中。单个失败不会自动重训或重跑；
整批有任何失败则退出码为2。每次必须用新输出目录，避免覆盖旧证据。

### 当前候选复现（工作站 Bash）

检查点SHA256：`43f488813d7ae5aa224dcb95e8208e3ead2c6764f55a8a8de2f5251acb2beffa`。
先定义完整参数，不能漏掉1Hz步频或v2任务：

```bash
cd /home/up70/dog/doublefeet-rl
candidate_args=(
  --task DoubleFeet-LineFollow-v2
  --checkpoint logs/rsl_rl/doublefeet_smooth/2026-10-24_19-12-58_iter21_headroom_weight_20261024_191253/model_7692.pt
  --override 'env.rewards.track_ang_vel.params.std=0.08'
  --override 'env.rewards.action_overflow.weight=-100'
  --override 'env.rewards.action_overflow.params.margin=0.8'
  --override 'env.rewards.yaw_error.weight=-1.0'
  --override 'env.commands.gait.frequency_hz=[1.0,1.0]'
  --override 'env.rewards.forward_error.weight=-1.0'
  --override 'agent.actor.distribution_cfg.std_range=[0.04,0.2]'
  --override 'env.commands.base_velocity.yaw_limit=0.12'
  --override 'env.commands.base_velocity.steering_mode=ground_pursuit'
  --override 'env.commands.base_velocity.tracker_max_jump=0.2'
  --override 'env.commands.base_velocity.pursuit_use_raw_far=True'
  --override 'env.commands.base_velocity.pursuit_yaw_gain=1.15'
)
```

重新评估新种子（每次使用尚不存在的输出文件）：

```bash
.venv/bin/python -m tools.evaluate_policy "${candidate_args[@]}" \
  --seconds 150 --num-envs 8 --seed 1701 --observation-noise \
  --output outputs/candidate_review_1701/evaluation.json
```

重新录制连续回放（关闭actor噪声，不代替上面的多起点评估）：

```bash
.venv/bin/python -m tools.render_policy "${candidate_args[@]}" \
  --seconds 150 --seed 1702 --format mp4 --view whole \
  --output outputs/candidate_review_1702
```

推荐稳定版现成回放：`outputs/iterations/iter21_headroom_weight/full_replay1603/replay.mp4`，
H.264、640×480、25fps、3750帧/150秒，无重置拼接；seed1603，固定起点。
数值证据：同目录上一级的 `lap150_1601.json` / `lap150_1602.json`，以及上述新增1702对照报告。
这些JSON的 `numeric_gate_pass=true`，但 `accepted` 按设计保持false：单次自动评估不代替最终人工审查。

移动机载相机必须设置 `CameraCfg.update_latest_camera_pose=True`。
锁定版本的默认值False会让渲染相机保持初始化世界位姿；仅通过六个静态观察点的识线测试
不能发现这个问题。项目现已显式启用随动并测试配置复制，最新工作站完整测试120项通过。
修复前的移动循线结果不能作为正常机载视觉闭环证据；无摄像头的平地步态评估不受影响。
同一第19轮模型和种子，固定起点从1.94秒丢线改善为30秒存活，随机起点由0/8改善为6/8，
第19轮当时仍存在弯道越界与横向误差；不可与上述第21轮冻结候选结果混淆。

## 初次流程验证记录（2026-10-23，非当前训练结果）

- 私有仓库：`https://github.com/shunzhi355/doublefeet-rl`。
- 工作站副本：`/home/up70/dog/doublefeet-rl`，独立 `.venv`，不依赖邻接 `robot-lab` 的包或环境。
- GPU：RTX 4080 16 GB；Ubuntu 22.04；Python 3.12.15、Isaac Lab 3.0.0rc1、Newton 1.5.0、PyTorch 2.11.0+cu130、RSL-RL 5.4.1。
- 工作站完整测试已通过 43 项，包括跨平台源文件指纹测试。
- `DoubleFeet-LineFollow-v0` 2 环境零动作运行及 4 环境、2 次 PPO 更新已完成，产生短训练检查点。
- 六个直道/弯道位置的真实机载 RGB 均达到至少 2/3 ROI 识线可信度。
- 原始 2 ms、无电机等效惯量的设置出现约 952 rad/s 的数值振荡。隔离试验：关闭电机后消除极端速度；仅缩小步长到 0.5 ms 仍有约 41 rad/s 的振荡；仅增加 `armature=0.0002 kg·m²` 后，150 步零动作测试最大关节速度约 0.050 rad/s、无跌倒/异常接触/丢线。
- 已将上述等效惯量初值同步到训练配置，保留 2 ms 物理步长和 50 Hz 策略频率。它不是实测参数，需通过实机辨识校准；未修改最大扭矩、空载转速或 CAD 质量。
- `tools.train_line` 会在零动作检查失败时阻止启动；旧配置的短训练检查点仅供调试，不得直接部署或用于正式续训。
- 修正后正式配置再次通过 Ruff、43 项测试和 150 步零动作验证（最大关节速度约 0.04962 rad/s，无终止）。32 环境、10 次 PPO 更新通过：7,680 transitions，末次 value loss 约 0.0139，未出现原始设置的数值爆炸。这仅是流程/数值检查，不是行走能力验收。

## 控制分工与传感器

机载 RGB 相机 → 逐区域黑线检测/连续关联 → `[vx, 0, wz]` → 220 维运动策略 → 10 个关节目标。

相机是安装在基座上的原生 `CameraCfg`，Newton Warp 渲染真实场景 RGB，不读取语义标签、世界坐标或预计算中线误差来冒充识线。

`update_latest_camera_pose=True` 只让渲染器跟随安装坐标系，不把全局位姿加入actor或视觉转向逻辑。

可选对照 `env.commands.base_velocity.steering_mode=ground_pursuit` 使用同一识线器，
将远ROI像素按内参、固定安装外参、AHRS重力投影和名义基座高度投影到局部地面，
再用 `wz=vx*2*y/(x²+y²)` 求转向。仍保留幅度和变化率限制；无效射线按丢线处理。
默认 `image_p` 保留旧实验；上面的第21轮候选显式启用新方法，不改变旧实验默认值。
它依赖局部平地、相机标定和可靠姿态，不读取仿真当前高度或地图位置；
姿态来源仍是理想AHRS代理，未额外实现硬件融合、延迟和漂移模型。

另一项独立可选对照 `env.commands.base_velocity.tracker_max_jump=0.20` 会在ROI获得线身份后
限制逐帧像素归一化跳变；暂时看不到原线时不自动跳到邻线，回合重置才清除身份。
默认None保留旧关联方式；阈值需与帧率、视场及机身角速度共同验证，不能直接视为实机定值。

地面前视点另有两个可选对照参数：`pursuit_use_raw_far=True` 在远ROI有效时使用实测线中心
而非三点直线拟合远端；`pursuit_yaw_gain` 默认1.0，在原幅度限幅之前缩放转向，
不改变actor输入单位、舵机参数或关节动作范围。实验覆盖参数必须随检查点保存。
目前 `--observation-noise` 扰动的是actor观测，视觉层使用的AHRS仍为理想代理；
不能将这种测试描述成完整的实机姿态融合噪声/延迟/漂移验证。

`tools.evaluate_policy --camera-trace-dir <新目录>` 可选保存每0.4秒的机载原图和只读诊断，
只记录首回合仍存活的环境；不强制额外渲染，也不把记录的世界位姿反馈到控制器。
诊断还记录实际前视像素和各ROI最后有效中心、当前有效性、是否已关联；无效ROI的中心可能陈旧，必须结合有效标志读取。
带图像记录与不带记录的运行尚未证明逐位等价，不能把没有重现失败的诊断轨迹标成原失败轨迹。

`tools.render_policy --format mp4 --seconds 150` 可流式录制连续回放（需要ffmpeg/libx264），
不会将3750张图像全部留在内存。仍需提供任务、检查点、输出新目录及该实验的完整覆盖参数；
最多180秒，首次失败立即停止，不拼接重置后的片段。GIF预览仍最多30秒。
回放使用play_mode、关闭actor观测噪声；它是外部视角检查，不能替代多起点带噪声的独立数值验收。

初始相机假设：相对基座位置 `(0.05,0,0.07) m`、向下俯视 40°、160×120、25 Hz；基座原点约在地面上方 0.181 m。这不是已标定的 OpenMV 实物参数；实际安装位置、镜头和摄像头支架质量仍需测量并同步到模型。

识线器使用近/中/远三个 ROI，关联上一帧候选线，忽略过宽横线和低对比图像；输出图像归一化偏移与有效 ROI 比例。该比例是启发式质量分数，不是经过标定的概率。三条纵线中默认跟踪初始化时最接近光轴的中线；偏离太远或遮挡时可能失去关联，不保证任意位置自动重定位。

`ImuCfg` 提供陀螺仪和加速度计。Actor 的角速度来自该 IMU；姿态采用 `PvaCfg` 的重力投影作为**理想已融合 AHRS 输出代理**，并在训练观测中加噪声。这里未实现原始加速度/陀螺仪融合，也未模拟完整 HI83 硬件延迟、偏置和漂移。Actor 不使用全局位置或机身真值线速度；关节位置/速度反馈仍必需。

## 目标与边界

- 目标沿中线顺时针行走：上方直线朝 +X。
- 速度目标 0.06 m/s，1 秒起步渐变；视觉有效时保持目标速度，丢线时减速，持续丢线 1 秒终止回合。
- 转向指令限制 ±0.25 rad/s，设置变化率限制；图像控制增益是仿真起点，需实机标定。
- Actor 保留 220 输入、10 输出，ELU 三层 128；相机图像不直接输入 MCU 上的动作网络。
- 地图真值仅用于随机重置、奖励、终止和评估指标；不参与相机转向指令计算。
- 每次重置随机选择直道或弯道位置，轻微横向/航向扰动。训练回合 30 秒学习局部路段，回放 150 秒允许观察完整一圈；短回合不能作为完成整圈的证明。
- 既有站立/直行任务保留；从零训练该任务不保证直接学会走路，必要时仍应采用站立、行走、转弯的课程训练。

## 安装与检查

```bash
cd /home/up70/dog/doublefeet-rl
uv sync --locked
uv run python -m tools.doctor
uv run pytest -q
uv run python -m tools.check_usd
uv run python -m tools.validate_line --steps 100
```

验证输出位于 `outputs/line_validation/`，包括六张原始摄像头 PNG 和 `report.json`。零动作测试同时检查有限观测、识线和异常关节速度；通过该粗筛也不代表动力学已精确标定或策略能站稳。

可以用 `--kp`、`--kd`、`--armature`、`--physics-dt`、`--save-mjcf` 做隔离的动力学诊断。这些参数只影响诊断进程，不会自动修改训练配置；不得在只通过诊断覆盖值后仍用旧配置开始训练。

PPO 流程检查：

```bash
uv run python -m tools.smoke --task DoubleFeet-LineFollow-v0
```

## 带验收门槛的正式启动

仅在动力学修复后执行；入口会重新检查资产与零动作动态稳定性：

```bash
uv run python -m tools.train_line --num-envs 32 --iterations 1500 --seed 43
```

日志与检查点写入 `logs/rsl_rl/doublefeet_line/`。可用 `tmux` 启动并保留训练会话；密码、GitHub 令牌不能写入命令脚本、日志或仓库。

### 2026-10-23 已启动的首次正式任务

- 会话：`doublefeet-line-20261023_151157`。
- 配置：32 环境、1500 次 PPO 迭代、seed 43；0.06 m/s 目标速度；后台运行并渲染机载 RGB。
- 启动日志：`logs/launch_20261023_151157.log`。
- 检查点目录：`logs/rsl_rl/doublefeet_line/2026-10-23_15-12-10_camera_imu_20261023_151208/`。
- 启动后核验时已到第 50 次迭代，产生 `model_0.pt` 和 `model_50.pt`，进程存活、GPU 正在运行。此处是核验快照，不代表阅读时的最新进度。

在工作站查看实时日志：

```bash
cd /home/up70/dog/doublefeet-rl
tail -f logs/launch_20261023_151157.log
```

断开 SSH 不会停止该任务。运行产物未上传 GitHub。第一次正式任务的目标是学习与验证，不应把早期检查点发送到真实机器人。

训练完成后必须验证实际沿线速度、横向偏差、存活时间、丢线率、跌倒率和连续整圈表现，不能只看总奖励或是否生成了 `.pt` 文件。
