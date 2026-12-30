# 运行指南与实验入口

　　[返回项目报告](README.md) · [实验日志](logs/lab_journal/README.md) · `project3` 分支

　　在项目根目录运行 `python3 scripts/ward_console.py`，同一个服务提供双狗和单狗两种模式。

- **[双狗协作](http://127.0.0.1:8765/fleet)**　分别给 A、B 下单。两只 Go1 轮流装药，在 S 弯让行，到床后由机械臂卸药上柜，再各自返回待命位。查看[操作步骤](#双狗协同调度床边卸药与返航)、[双单配送时间线](logs/lab_journal/assets/2026-12-25_fleet-timeline.png)和[联调记录](logs/lab_journal/r2026-12-25_d2-fleet-delivery.md)。
- **[单狗控制台](http://127.0.0.1:8765/)**　输入药品和床号，查看选药、装筐、在线建图与到床验货。重复发送同一指令会重新执行，每轮单独保存录像和日志。查看[独立任务终端](http://127.0.0.1:8765/terminal)和[演示与录制说明](#双相机网页演示)。

　　12 月 29 日单狗速度斜坡版共测 10 轮，9 单装药放行，9 单送达。第 6 轮在选药时中止。[十轮复核与失败录像](output/dual_benchmark/20261229T071442_413410Z_D2_ten/单狗十轮复核_公开版.html) · [附录 B 实验表](output/dual_benchmark/20261229T071442_413410Z_D2_ten/汇总分析/09_附录B单狗十轮记录.csv) · [实验日志与复跑命令](logs/lab_journal/r2026-12-29_d2-single-ramp-ten.md)

　　12 月 25 日和 29 日的三批单狗十轮实验均提供逐轮数据和核验图，30 份完整交互回放保留在本地。复核页需保留仓库目录结构，在本机浏览器打开。另可下载种子 101 的单狗演示，查看[Go1 载药步态 5 倍慢放](output/go1_policy/20261225T014335_572074Z_pretrained_101_BED_02/gait.mp4) · [糖浆瓶送到 2 号床的离线回放](output/go1_policy/20261225T014335_572074Z_pretrained_101_BED_02/demo.html)。

　　单狗模式下，UR5e 从药台抓起指定药瓶，转动腕部相机寻找 Go1 背筐，把瓶子放进防倒座。夹爪退开、相机确认装药无误后，Go1 从空白地图开始，用 360° 模拟激光雷达边走边建图，在线更新 A* 路线，绕过隔墙和护理推车，进入指定病房并停到床前。

　　[查看激光扫描和 A* 改道](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/slam.mp4) · [封路停车回放](output/delivery/20261216T075039_606768Z_blocked_blue_BED_02_101/slam.mp4) · [2 号病房全程录像](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/delivery.mp4) · [1 号病房全程录像](output/delivery/20261216T074928_883607Z_normal_red_BED_01_4601/delivery.mp4) · [腕部相机安装位置](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/wrist_mount.jpg) · [药筐定位画面](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/tray_wrist.png) · [三种药瓶](output/bottles/20261216T070823_672853Z_rgbd/lineup.png) · [实验日志](logs/lab_journal/r2026-12-16_d-lidar-slam-astar.md)


## 双狗协同调度、床边卸药与返航

　　单狗、双狗的预训练步态都已使用[速度斜坡](robots/go1_policy/README.md)。前进、转向和正常制动逐步过渡，双狗在获准通行的路段内连续通过普通路点。见[起停曲线和载药回归](logs/lab_journal/r2026-12-29_go1-ramp.md)。

　　已在默认端口启动控制台时，可直接打开[双狗调度](http://127.0.0.1:8765/fleet)。如果希望另用端口，下面的命令会在 8876 提供[双狗调度](http://127.0.0.1:8876/fleet)和[单狗首页](http://127.0.0.1:8876/)。

```bash
python3 scripts/ward_console.py --port 8876
```

1. 在 A 或 B 的卡片上选择药品和床号，点击对应的下单按钮。另一只狗保持待命，直到收到自己的指令。两只狗均可先接单。
2. 例如先让 B 送片剂瓶到 2 号床，等 B 装药时再让 A 送糖浆瓶到 1 号床。两只狗在同一场景运动，药房交接位、S 弯和同一床位依次使用。地图的实线是已走轨迹，虚线是当前阶段的计划路线，H 是入弯前的候停点。
3. 到站后，床边 UR5e 通过腕部相机定位药瓶，夹起、试提、放上床边接药柜并复核。机械臂撤离后，机器狗等待返航许可，自行回到装填区的专属待命位。回到待命后可再次下单。点开地图、实时画面或任一核验缩略图可放大查看。
4. 药台每种药品只有一瓶，下单即预留。全部回到待命或仿真异常停止后，可以点“重置场景”恢复三瓶库存。刷新网页会重新连接当前场景，不会补货或重发订单。

　　双狗版本使用种子 101、已知地图 A*、各狗独立的本体里程计、预训练巡航和解析步态对位。药品识别使用彩色封签与本地 RGB-D，不调用云端。原单狗页面仍提供千问选药和在线激光建图。双狗记录保存在 `output/fleet/<运行编号>/`，包含 `result.json`、`trajectory.csv` 及分单核验图。查看[双狗网页实测](output/fleet/20261225T032801_530325Z_fleet_101/fleet-beds.png)和[联调日志](logs/lab_journal/r2026-12-25_d2-fleet-delivery.md)。

　　以下命令依次验证控制隔离、床边抓放、调度规则和完整双单配送。最后一项离线运行至两狗返航，无需启动网页。

```bash
python3 scripts/test_fleet_dog.py
python3 scripts/test_bedside.py
python3 scripts/test_fleet.py --delivery
```

## 2026 年 12 月 25 日预训练步态验收

　　[实验日志](logs/lab_journal/r2026-12-25_d2-pretrained-ten.md) · [逐轮结果](output/dual_benchmark/20261225T023919_535365Z_D2_ten/汇总分析/01_逐轮结果.csv) · [两版同种子对照](output/dual_benchmark/20261225T023919_535365Z_D2_ten/汇总分析/10_两版同种子对照.csv) · [首轮中止画面](output/dual_benchmark/20261225T023919_535365Z_D2_ten/图表/07_第1轮背筐连续核验中止.png)

　　按提交 197873c 的 Go1 预训练步态，以 10 个种子重新调用千问并执行完整仿真。9 单成功装药放行，8 单送达，成功订单平均仿真用时 84.13 秒。第 1 轮载荷倾倒后连续两次核验不确定，第 6 轮选药中止。原解析步态的历史结果另列。

　　从项目根运行下列命令可对两批资料离线复算，不会发起新请求。

```bash
.venv/bin/python -B scripts/analyze_d2_pretrained.py output/dual_benchmark/20261225T023919_535365Z_D2_ten output/dual_benchmark/20261225T012250_287754Z_D2_ten
```

## Go1 预训练步态

　　双相机命令和网页控制台新任务默认启用 [MuJoCo Playground 的 Go1 权重](robots/go1_policy/README.md)。机器人在装药时保持站姿，机械臂撤离且交接通过后，运控网络以 50 Hz 更新 12 个腿部关节。命令行给 `run_qwen.py` 或 `ward_console.py` 加 `--gait analytic` 可选回原解析步态。运行中的旧控制台需重新启动才会加载修改。权重已保存在移动盘，使用现有 OpenCV DNN 运行，校验或推理异常会明确报错。

　　以下入口均在本机运行，不调用千问。第一条检查控制接口。第二条核对历史千问选药输入并复用选中的编号，重新完成抓取、装筐、SLAM 导航和验货，将录像及单文件回放写入 `output/go1_policy/`。第三条在已知地图上单独测试三种预装药瓶、两个床位。详见[实验日志与失败记录](logs/lab_journal/r2026-12-25_go1-policy.md)。

```bash
python3 scripts/test_go1_policy.py
python3 scripts/evaluate_go1_policy.py --clip --web
python3 scripts/test_go1.py --gait pretrained
```

## 2026 年 12 月 25 日解析步态十种子对照

　　[实验日志](logs/lab_journal/r2026-12-25_d2-ten-seeds.md)　[试验方案](output/dual_benchmark/20261225T012250_287754Z_D2_ten/protocol.json)　[逐轮数据](output/dual_benchmark/20261225T012250_287754Z_D2_ten/汇总分析/01_逐轮结果.csv)　[障碍与路径](output/dual_benchmark/20261225T012250_287754Z_D2_ten/图表/08_十轮障碍布局及导航估计.png)

　　10 轮变换药品、床位和两处障碍，9 轮送达，1 轮在抓取前被拒绝。进入导航的 9 轮均到站。成功任务的平均仿真耗时为 80.95 秒。这批历史结果使用原解析步态。运行 `python3 scripts/run_d2_trials.py` 会按相同订单新开一批试验，默认使用更新后的双相机运控设置。此命令会调用云端模型。原交互网页仍使用固定种子 101。

## 双相机网页演示

　　在项目根目录运行下面的命令，打开[单狗控制台](http://127.0.0.1:8765/)。如果旧服务还在运行，先停止旧进程，重新启动后刷新网页。

```bash
python3 scripts/ward_console.py
```

1. 选择药品和床位，或输入“把糖浆瓶送到2号床”，点击“开始新任务”。每次受理都会创建新编号、重新启动 MuJoCo、拍摄药台并在选药时调用千问。进入识别阶段后每轮最多请求一次，可能产生费用。只输入教学任务，请勿输入个人信息。
2. 点击相机画面可放大，装药放行后可看激光建图。运行中刷新网页会接回本轮仿真。结束后主页面停在本轮末帧。服务重启后进入待命，识别失败会中止本轮。
3. 打开“任务终端”的[独立窗口](http://127.0.0.1:8765/terminal)，或点右侧展开按钮。两处都逐行显示本轮 `run_qwen.py` 进程合并的标准输出和错误输出，不限制行数和单行长度。疑似凭据行会被替换。向上滚动可暂停跟随，点“跳至最新”恢复。可下载已收到的日志。窗口只读，仅显示本轮任务进程的输出。
4. 画面下方会显示运行编号。录制完成后，点“回看本轮”在新页面查看本轮时间轴和事件摘要，或点“下载 MP4”。只有手动打开回放才会看到播放控件。已有录像均留在移动盘，开始下一单前无需另存。

　　每轮保存在 `output/dual_camera/<运行编号>/`。有画面时会导出交互回放 `demo.html` 和视频 `dual.mp4`，可查看顶部、狗背、腕部或导航地图。视频按仿真时间编码，不包含联网等待或网页操作。中途失败会保存已采集的片段，启动时就失败则可查 `terminal.log`。终端日志随输出写入，仿真结果记录在 `result.json`。回放页的“事件摘要”按时间轴生成，完整任务日志保留在终端中。

　　实时任务和回放均可拖动倍速滑条、按加减键、输入 0.10 到 4.00 之间的数字后回车，或按 1× 复位。首次使用默认 1×，以后沿用浏览器保存值。1× 以每秒推进一个仿真秒为目标，模型等待另计，实际速度受主机负载约束。命令行可指定 `--speed 1.37`。旧页面须刷新以加载新控制台。

　　服务仅监听 Linux 本机。远端电脑可通过 `ssh -N -L 8765:127.0.0.1:8765 用户名@Linux主机地址` 转发后打开相同地址。已建立转发时无需重复运行。网页固定用种子 101、三种白色封签和两件干扰物，便于比较不同指令。顶部画面只供观看，决策使用腕部与狗背 RGB-D、激光和本体反馈。到站距离由 SLAM 估计。

　　[重复任务与终端验证](logs/lab_journal/r2026-12-30_live-console.md) · [网页调速](logs/lab_journal/r2026-12-23_console-speed.md) · [早期实测日志](logs/lab_journal/r2026-12-23_dual-camera-web.md)

　　历史录像示例包括 [1× 回放](output/dual_camera/20261223T073414_698390Z_101_BED_02/demo.html)、[糖浆瓶到 2 号床](output/dual_camera/20261223T071319_107885Z_101_BED_02/demo.html)、[片剂瓶到 2 号床](output/dual_camera/20261223T071057_769243Z_101_BED_02/demo.html)和[滴眼液到 1 号床](output/dual_camera/20261223T070908_932524Z_101_BED_01/demo.html)。

　　单独从命令行执行同一项联网任务并导出两种录像，可运行

```bash
python3 scripts/run_qwen.py --instruction "把糖浆瓶送到2号床" --seed 101 --colors white white white --distractors 2 --web --video
```

## 千问视觉选药（联网）

当前默认使用 `qwen3-vl-plus`，可加 `--model qwen3.8-flash` 切回 Flash。两者不会自动互相重试。历史近景版见[同图测试与完整配送复核](logs/lab_journal/r2026-12-18_qwen_vl_plus.md)。

　　在项目根目录执行下面的命令即可。程序自动读取本机已配置的 `~/.config/ward-qwen/api-key`，无需重新输入密钥，也无需重启终端。非空进程环境变量 `DASHSCOPE_API_KEY` 可覆盖文件中的密钥。密钥文件只读，不复制进项目、运行记录或版本库。每次选药最多调用一次云端视觉接口，消耗模型额度，可能产生费用。

　　运行 `python3 scripts/run_qwen.py --check-key` 可只检查是否成功读取并显示来源，不显示密钥，不调用 API。文件缺失、不可读、为空或格式异常时会报错。显式使用 `--key-stdin` 时，只读取非交互标准输入。

```bash
python3 scripts/run_qwen.py --instruction "把滴眼液送到1号床" --seed 4601 --colors blue white red --view
python3 scripts/run_qwen.py --instruction "把糖浆瓶送到2号床" --seed 101 --colors white white white --handoff-only
```

- 第一条执行完整配送。去掉 `--view` 即可离屏运行。第二条只验证选药、装筐与放行。加 `--video` 可录制仿真。
- 指令明确写一种道具（片剂瓶、糖浆瓶、滴眼液瓶）与一个床位（1 号或 2 号）。`--colors` 顺序固定为片剂、糖浆、滴眼液，颜色取 red、blue、white，可重复。省略时由种子决定。改变的是顶部封签和标签色带，原瓶身和瓶盖材质保留。
- 默认加入带盖罐和纸盒两件干扰物。腕部 RGB-D 先观察交接位，再从药台画面分割所有候选并编号。千问只接收带编号的 RGB 图和指令。
- 由腕部深度拟合桌面和可见边界，从实测高度确定夹持带，并按手指间隙和接近方向选择闭合角。带药复测背筐，放下后腕部回看药台，狗背相机核验筐内物品。
- 单轮保存在 `output/dual_camera/<运行编号>/`，包括 `pickup_rgb.png`、`pickup_rgb.npy`、`pickup_rgb.json`、`qwen_input.jpg`、`qwen_decision.json`、`result.json`、`trajectory.csv` 等。加 `--web` 录制并打包回放。
- 出现 `QWEN_UNCERTAIN` 时，新版在 `qwen_decision.json` 的 `rejected_reply` 保留校验过格式的各候选标签、编号、指令药品和床号，`issues` 列出失败条件。只有通过校验的结果才写入 `decision` 并允许机械臂继续。旧记录不回填。

　　[第 6 轮复核](logs/lab_journal/r2026-12-29_qwen-3770.md)中，千问在原条件下 5 次都选对 5 号，同时把 1 号糖浆瓶也标成滴眼液，触发目标不唯一。[原始回复](output/qwen_replay/20261229T132557_611869Z_3770/trial_001.json) · [全部复测记录](output/qwen_replay/20261229T132557_611869Z_3770/trials.csv)。下面两条命令只在本机运行，第一条从存档重新生成编号图，第二条从头仿真至拍摄时刻。两者均不请求千问。

```bash
python3 scripts/replay_qwen_3770.py
python3 scripts/analysis/check_qwen_3770_scene.py
```

　　`scripts/replay_qwen_3770.py` 的 `--run` 选项会把原始仿真编号图与指令发往百炼，消耗 API 额度。默认计划 14 次，配合 `--groups original` 只执行原条件 5 次。每次将模型文本、解析结果、具体校验问题、耗时和用量写入 `output/qwen_replay/<运行编号>/trial_*.json`。离线复核命令为 `python3 scripts/analysis/stats_qwen_3770.py output/qwen_replay/<运行编号>`。

## 查看感知相机与背筐安装

　　当前千问入口和相机巡检只编译腕部与狗背相机。顶部展示使用 MuJoCo 自由视角，不改变传感器清单。

　　`basket_camera` 已固定到狗背雷达上方的小支架，朝后下方观察药筐，旧的高杆顶视相机已移除。筐内检查从同帧 RGB-D 中检测四角 ArUco，估计筐相对于相机的位姿，再计算药瓶在筐内的位置；定位不读取仿真的筐真实位姿。相机内参仍使用仿真已知设置。

　　背筐原本已刚性连接在狗躯干上，但底部可见支撑不足。现在补齐两条导轨和四个脚座，连接狗背与筐底架。雷达、相机安装件及筐支撑具有质量和碰撞，总增质量约 143 g，保持原筐高度和内部尺寸。

　　在项目根执行以下命令，按 N、P 切换两个相机，按 A 返回总览。巡检不调用千问，输出位于 `output/environment_check/<运行编号>/`。

```bash
python3 scripts/view_cameras.py --view
```

　　[本轮相机清单](output/environment_check/20261223T070218_900812Z_cameras/cameras.json) · [两台相机外观](output/environment_check/20261223T070218_900812Z_cameras/all_cameras.png)

## 历史对照入口 run_delivery.py

　　以下旧版离线入口保留原相机与真值评分，供回归对照，不用于双相机验收。

```text
python3 scripts/run_delivery.py --target blue --bed BED_02 --seed 101 --view
python3 scripts/run_delivery.py --target red --bed BED_01 --seed 4601 --video
python3 scripts/run_delivery.py --target green --bed BED_01 --seed 4605
```

　　第一条打开 MuJoCo 实时窗口，交接后左下角显示激光扫描和实时建图，右下角显示筐内情况。第二条离屏录制配送全过程 delivery.mp4 和建图录像 slam.mp4。第三条只保存关键帧和数据。可以同时使用 `--view --video`。省略的参数取自[默认订单](config/ward.json)，也可通过 `--config` 指定其他 JSON。桌面模式允许交互，人工干预计为未知。自动验收使用离屏模式。

　　现场配置为 Ubuntu 22.04.5、Python 3.13.12、MuJoCo 3.17.0、NumPy 2.5.5 和 OpenCV 无窗口版 5.1.0.95。入口自行切换到移动硬盘内的环境。模型可离线加载。[依赖清单](requirements.txt) · [机器人来源和许可证](robots/README.md) · [瓶子来源和物理尺寸](scene/bottles/README.md)

## 核对仿真里实际用了什么

| 对象 | 来源与项目改动 |
| --- | --- |
| UR5e、Robotiq 2F-85、Unitree Go1 | Google DeepMind 的 MuJoCo Menagerie。取上游 XML、网格、关节、惯量和驱动器，在内存中装配。Go1 足垫接触参数按平地载重调整。 |
| 片剂瓶、糖浆瓶、滴眼液瓶 | Mint 的三份 CC0 GLB。保留网格和贴图，调整尺寸，增加 A/B/C 教学标签和红、绿、蓝封签。碰撞按瓶身和瓶颈分别近似成圆柱。 |
| 背筐、瓶座、四角标记、腕部镜头和支架 | [项目装配程序](scripts/dispensary.py)。背筐刚性安装在躯干，瓶子有独立自由关节，靠指垫接触夹持，松爪后由底板和瓶座承托。 |
| 取药房、两间独立病房、走廊、推车和病床 | [医院场景](scripts/hospital.py)按 16 × 10 米范围搭建。三处 1.6 米门洞，两道错开的长隔墙形成 S 弯，两辆车停在由种子决定的位置。 |
| 地图和步态 | [激光 SLAM](scripts/laser_slam.py)在行走中估计机身位置和朝向，[在线 A*](scripts/scan_planner.py)用激光建立的 5 厘米栅格选路，[预训练运控程序](scripts/go1_policy.py)根据速度请求和本体反馈控制 12 个腿部关节。图中黄色是规划路线，青色是采样轨迹。[2 号床路线](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/route.png) · [1 号床路线](output/delivery/20261216T074928_883607Z_normal_red_BED_01_4601/route.png) |

　　[项目书第 4.4 节](doc/6945340.pdf#page=5)采用宇树的表述，表 1 另列 Spot。本版按组内方案选用 Go1。双相机入口默认使用预训练运动策略。历史对照入口 `run_delivery.py` 继续使用[原解析步态](scripts/go1.py)，通过单腿逆运动学和关节反馈行走。

## 如何观看激光建图

　　[默认订单](config/ward.json)使用 `slam`。在移动盘内通过 Python、MuJoCo、NumPy 和 OpenCV 运行，无 ROS 依赖。只录制建图过程可在项目根目录运行下面第一条。第二条让机器人实际遇上封路，第三条复现前一版已知地图对照。封路测试会按配送失败返回 1。

```text
python3 scripts/run_delivery.py --slam-video
python3 scripts/run_delivery.py --scenario blocked --slam-video
python3 scripts/run_delivery.py --navigation known --view
```

　　[首帧](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/slam_first.png)只有当前可见的墙和门。[走廊中段](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/slam_corridor.png)可见绕过第一道墙后出现的新通道。[到站地图](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/slam_final.png)保留没看过的区域。深蓝为未知，灰蓝为空闲，白色为障碍，浅蓝为激光束，红点为回波，粉圈为目标，绿色为定位轨迹。黄色虚线为未知区的暂定路径，实线为在已观测区域内的路径。尚未到达的路段会随新扫描改变。

　　雷达按 10 Hz 发射 360 束水平射线，最远 6 米。局部速度和陀螺仪读数用于推算运动，点到线 ICP 将当前扫描对齐到已积累的点图，修正里程漂移。[建图与重规划](scripts/slam_navigation.py)从全未知状态开始，用每条射线首个回波更新占据格，沿途标空闲。新观测挡住剩余路径时重新运行 A*。规划会考虑未知区的额外代价，执行前检查最近 55 厘米是否已观测。无路或失去定位时停止，不切换到已知地图。

　　初始位置取交接位标称值，床前停靠点事先给定。医院布局只用于生成物理环境、评测和已知地图对照。激光模拟仅检测医院实体碰撞几何，采用水平扫描面。这个增量式二维 SLAM 没有回环优化或全局重定位。它在仿真中使用带噪声的机身局部速度计，尚未验证真实四足的腿部里程计。

　　每轮的 [slam_scans.npz](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/slam_scans.npz) 保存量程、命中、射线角度、估计位姿、纯里程轨迹、各帧待走路线和最终格网。`trajectory.csv` 中 `control_x_m`、`control_y_m`、`control_yaw_rad` 是控制器的输入。前面的 `x_m`、`y_m`、`yaw_rad` 是评测真值。`result.json` 的 `slam.plans` 记录每一次规划，`planned_xy_m` 将各次更新前走过的参考路段和最后一次规划拼接，`route.png` 是事后在完整场景上核对的俯视图。

## 怎样确定抓取点和放药点

1. [药台相机](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/pickup_detection.png)看瓶盖上的彩色封签，同时检查形状、直径、深度和瓶高。[药瓶识别](scripts/bottles.py)将像素反投影到三维，根据已知夹持带高度给出抓取点。识别目标是教学瓶的类别，瓶身文字只作展示。
2. Go1 四足着地并连续停稳 0.40 秒后，[交接位固定相机](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/tray_initial.png)读取四角的 ArUco 码。夹爪试抬后[再拍一次](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/tray_recheck.png)，两次观测一致才向筐上方移动。
3. [腕部相机](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/tray_wrist.png)固定在夹爪基座一侧。夹着瓶子从上方拍摄，由[视觉定位](scripts/tray_vision.py)结合多个码的角点、深度、相机标定及机械臂正运动学求出筐底中心和法向。[放药程序](scripts/visual_loading.py)以这次腕部测量生成最终下放目标，指尖中心比瓶子的夹持高度额外抬高 10 毫米，松爪落座。两次定位相差超过 5 毫米或 3°、有效码少于两个、几何校验失败都会中止。
4. [随筐相机](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/basket_final.png)只在筐内局部坐标系复核药品和落座情况。机械臂已让开、连续多帧通过后，[交接状态机](scripts/handoff.py)才下发一个床位目标。Go1 在交接期间需保持静止，机械臂按测得的目标执行下放。

　　[抓取控制](scripts/arm_control.py)在闭合 0.65 秒后读取 MuJoCo 接触，左右各至少一块指垫接触同一药瓶，单个接触的法向力须大于 0.005 N。试抬目标 60 毫米，等待 0.22 秒后确认夹爪中心相对视觉抓取点升高至少 40 毫米且仍有双侧接触。松爪前再检查一次。控制器用仿真接触对象编号排除同时夹到多个瓶子，不能据此判断药品类别。独立评分还要检查订单瓶实际抬升，随筐相机负责放行前验货。[蓝瓶试抬图](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/verify_lift.jpg) · [故意装错药后的验货图](output/delivery/20261216T075038_845234Z_faults/20261216T075038_845234Z_faults_05_wrong-box_101/basket_final.png)

　　抓放控制不读取筐的世界坐标。装药前的停靠判定使用机身仿真状态。默认导航只用估计位姿跟踪路线。[独立验收器](scripts/delivery_evaluation.py)会用仿真真值记录定位误差、碰撞和药瓶相对筐的位置，并在出现物理故障时终止试验。每个物理步为 2 毫秒，到床时需在半径 22 厘米内连续 0.75 秒满足线速度 ≤ 0.04 m/s、角速度 ≤ 0.10 rad/s、机身倾角 ≤ 10° 和瓶底着座。上述阈值由本组设定。

## 查看原始观测与复现实验

　　每轮输出在 `output/delivery/<运行编号>/`。先看[本轮结果](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/result.json)的 `tray_views` 和 `arm.stages`，再对照 `tray_initial`、`tray_recheck`、`tray_wrist` 三组文件。每组的 `_rgb.png` 是原始图，`_depth_m.npy` 是单位为米的深度，`.png` 是标注图。故障发生前已有的观测也会保存。交接通过后才写 `navigation_goal.json`，行走时记录 `trajectory.csv`。到床可看[床边仿真画面](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/bedside.jpg)和[随筐画面](output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/basket_arrival.png)。

```text
python3 scripts/test_delivery.py --record output/delivery/20261216T074928_330250Z_normal_blue_BED_02_101/result.json
python3 scripts/test_tray_vision.py --record
python3 scripts/test_bottles.py --record
python3 scripts/run_handoff.py --target blue --seed 101 --scenario wrist-covered --view
python3 scripts/check_handoff.py
python3 scripts/check_delivery.py --jobs 4
python3 scripts/check_delivery.py --faults --jobs 2
python3 project_env.py run -m unittest discover -s scripts
```

　　第一条重算药筐位姿与下放命令，再逐帧重建激光格网，核对 A* 路线、控制所用位姿和速度命令。第二条固定机身、改变筐的安装位置或遮挡标记。第三条检查药品识别。第四条遮住腕部镜头，观察机械臂如何停止。只看取药和交接可用 `run_handoff.py`，正常交接结束于 `RELEASED`，故障验收以正确拒绝为通过。[14 项交接检查](output/handoff/20261216T071840_225001Z_acceptance/summary.json)

　　完整配送使用[预先固定的十轮订单](config/delivery_trials.json)。不指定 `--jobs` 时按顺序跑。批次保留[逐轮数据](output/delivery/20261216T074927_148537Z_acceptance/trials.csv)、[汇总](output/delivery/20261216T074927_148537Z_acceptance/summary.json)和[耗时图](output/delivery/20261216T074927_148537Z_acceptance/times.png)。[八个故障用例](output/delivery/20261216T075038_845234Z_faults/summary.json)独立计数。单独执行 `run_delivery.py --scenario 故障名` 时，未配送成功返回 1，批量故障测试按是否正确拦截计分。

| 故障名 | 预期结果 |
| --- | --- |
| `markers-hidden` | 固定相机看不到标记，停止取药 |
| `wrist-covered` | 腕部相机被遮住，在松爪前停止 |
| `wrong-box` | 故意装入另一种药瓶，随筐相机报告 `wrong_box`，禁止出发 |
| `blocked` | 探索后发现走廊被隔板封死，报告 `NO_PATH` 并制动 |
| `lidar-off` | 导航第 4 秒切断激光，连续丢失 5 帧后报告 `LOCALIZATION_LOST`，停车 |
| `collision` | 忽略转弯指令，检测到撞墙，`COLLISION` |
| `drop` | 对药瓶施加短时外力，检测到失去约束，`CARGO_LOST` |
| `wrong-bed` | 停稳在另一张床前，`WRONG_BED` |

　　交接单测另支持 `empty`、`on-rim`、`arm-in-way`、`not-docked` 和 `dock-lost`。可运行 `python3 scripts/test_go1.py` 单独验证提前放好药瓶时的行走。该测试不包含机械臂装药。

## 历史对照实验　色块药盒与固定筐

　　以下入口保留早期模块 1、2 的回归测试，使用旧药盒和固定筐。查看带腕部相机和真实瓶型的当前演示请用页首的 `run_delivery.py`。

　　在项目根目录任选目标 `red`、`green`、`blue`。下面这条命令打开 MuJoCo 窗口，按本轮相机观测控制 UR5e，结束时自动保存结果。固定整数种子可复现三盒的初始位置与朝向。

```text
python3 scripts/run_pick_place.py --target blue --seed 101 --view
```

　　单独验收视觉时运行第一条，打开本轮目录中的 `camera.png`、`detected.png`，对照原图、三类轮廓、目标中心和白色夹持方向线。第二条在无窗口模式下执行完整抓放并保存 `pick_place.mp4`。终端会打印每个动作和结果文件的绝对路径。

```text
python3 scripts/run_pick_place.py --target green --seed 7 --vision-only
python3 scripts/run_pick_place.py --target red --seed 42 --video
```

　　每次从头复位，在 `output/pick_place/<运行编号>_<颜色>_<种子>/` 新建记录。视觉从固定相机 RGB 中解析三个等高盒顶的色标，保存世界系、UR 基座系的抓取点（米）和闭合方向（弧度）。本工位允许的平面中心误差为 5 mm，闭合轴按 180° 对称比较，允许误差为 8°。相机标定使用仿真相机的内外参和已知盒顶高度。视觉观测失败即停止发抓取指令。

　　`result.json` 中的 `arm.stages` 给出夹爪接近、闭合、试抬、装筐、撤臂各阶段的结果。`physical_evaluation_only` 单独检查双侧指垫接触时目标上升至少 30 mm，释放后整盒在筐内、接触筐底并连续静止至少 0.4 秒。成功时终端显示“通过”，退出码为 0，失败则保留当时的记录。夹持和运输由 MuJoCo 接触动力学完成。模拟器的药盒真值用于试抬、放置的结果检查以及误差统计。两模块验收使用工位固定筐。窗口模式需要桌面会话，无窗口模式需要可用的 EGL 离屏渲染。

　　组内实现了同场装配、图像检测与投影、动作顺序、关节控制、接触验证及独立验收。机械臂逆解参考了 mjctrl 的阻尼雅可比算法，原例及许可证已保留在本盘。[视觉代码](scripts/perception.py) · [控制代码](scripts/arm_control.py) · [参考算法和许可证](scripts/third_party/mjctrl/LICENSE)

　　要复验全部颜色和失败分支，可运行下面的命令。第一条使用 11 个布局检验三色定位，并检验缺失、同色双目标和遮挡。第二条在 5 个布局上分别抓三种颜色，汇总 15 次实抓的逐轮数据到 `trials.csv`。可用 `--seeds 11 19 127` 替换第二条的默认布局。第三条检查抓空、不可达和撞台时能否正确停止。批量验收使用无窗口模式并记录零人工干预。可交互的桌面演示将干预次数记为未知。

```text
python3 scripts/test_perception.py
python3 scripts/check_pick_place.py
python3 scripts/test_arm_control.py
```

## 验证当前环境

　　在项目根目录运行下面的命令。它会推进药盒自由落体，分别驱动机械臂与夹爪，拍摄两个位置的药盒并标出识别结果，最后短暂显示药台窗口并自动关闭。

```text
python3 project_env.py check --models --window
```

　　没有桌面会话时可以只做模型和离屏相机检查。每次运行都会复位场景，在 `experiments/environment_check/` 下新建带时间戳的目录，并在终端打印结果文件的位置。成功时 `result.json` 中的 `passed` 为 `true`，同目录保存原图和标注图。

```text
python3 project_env.py check --models
```

## 在桌面查看机械臂

　　下列命令打开 UR5e 的交互窗口，可旋转视角并查看关节。要查看夹爪，将场景路径换成 `robots/robotiq_2f85/scene.xml`。

```text
python3 project_env.py run -m mujoco.viewer --mjcf=robots/universal_robots_ur5e/scene.xml
```

## 重建与路径

　　首次配置或重建时使用已验证的 Python 3.13 基础解释器。本机默认的 `python3` 来自已有的 Miniconda 3.13.12。下面的命令在盘内创建或补齐 `.venv/`，按锁定清单安装依赖并检查兼容性。项目包位于盘内，基础解释器和图形驱动由主机提供。换机或移动挂载点后，若基础解释器路径发生变化，需在新位置重建虚拟环境。

```text
python3 project_env.py setup
```

　　通过 `project_env.py run` 运行项目代码时，入口会使用盘内解释器，将 pip 和图形缓存指向 `.cache/`、临时目录指向 `.tmp/`。路径按入口文件定位，适用于当前带中文的挂载路径。模型和测试场景分别位于 `robots/` 和 `scene/`。再次运行验证即从设置的初始姿态开始。[项目路径约定](AGENTS.md)

　　环境检查保留独立模型与单红盒的历史基线。模块 1、2 使用装配后的工位入口。Yhand Mini 的配套工具按到货主控确定。[实验日志目录](logs/lab_journal/README.md)
