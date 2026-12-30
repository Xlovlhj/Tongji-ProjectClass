# 12 月 30 日 · 双狗协作与步态更新提交记录

[项目首页](../../README.md) · [运行指南](../../GUIDE.md) · [实验日志目录](README.md) · [逐文件清单](assets/2026-12-30_project3-files.csv) · [本次功能、数据与文档差异](https://github.com/Xlovlhj/Tongji-ProjectClass/compare/197873c3acbf1b2dfd69ad41a94d3f7041532a30...22b3b17288faf7daac02cb1310cdb4758c7cdb93)

　　此次更新以 12 月 25 日的预训练步态版本 [197873c](https://github.com/Xlovlhj/Tongji-ProjectClass/commit/197873c3acbf1b2dfd69ad41a94d3f7041532a30) 为起点，发布到 [project3 分支](https://github.com/Xlovlhj/Tongji-ProjectClass/tree/project3)。从控制台打开 `/fleet`，可以让两只 Go1 分别接单、轮流通过窄通道、在床边卸药并返航。单狗保留在线选药与激光建图，使用新版起停控制，并能逐单回看录像和查找失败原因。

## 一、每笔提交包含什么

　　前八笔提交共涉及 1,703 个不同文件，含新增 1,672 个、修改 30 个和原样移动 1 个。按提交逐笔统计共有 1,706 条变更，三个分析脚本分别在功能提交和公开数据适配时修改过。文件清单记录每次操作的完整提交号、时间、路径、Git 对象编号及字节数。A 表示新增，M 表示修改，R100 表示内容不变的移动。

| 顺序 | GitHub 提交 | 主题 | 文件操作 |
| --- | --- | --- | --- |
| 1 | [7726639](https://github.com/Xlovlhj/Tongji-ProjectClass/commit/77266391294542868bb38ada5f53e4d7f0b9c971) | 完善 Go1 预训练步态的起停、转向与独立评分 | 新增 1、修改 6 |
| 2 | [d7f02f5](https://github.com/Xlovlhj/Tongji-ProjectClass/commit/d7f02f5fdc9ba2ffc498590da062fb3edfa1a1d0) | 加入双 Go1 共享场景调度、床边取药与返航 | 新增 11 |
| 3 | [dc33081](https://github.com/Xlovlhj/Tongji-ProjectClass/commit/dc330817b930b5fa962254fcdf18155d8b322c00) | 接入双狗调度页，分离单狗实时任务、双终端和录像 | 新增 4、修改 5 |
| 4 | [b9b1350](https://github.com/Xlovlhj/Tongji-ProjectClass/commit/b9b13505f1b3c64402fec1227d8b752883ab5369) | 补齐十种子配送评估、载荷对照和选药中止复核 | 新增 11、修改 1 |
| 5 | [b00b576](https://github.com/Xlovlhj/Tongji-ProjectClass/commit/b00b576588dc809f0b13ac94307993114bb7fb9f) | 保存双狗配送轨迹、步态对照和控制台离线验证 | 新增 515、修改 1 |
| 6 | [a7843a9](https://github.com/Xlovlhj/Tongji-ProjectClass/commit/a7843a9f398f4acfd1fd015769effa1f85a0e0f8) | 归档三批十种子试验、失败短片和选药复测数据 | 新增 1072、修改 2 |
| 7 | [c5c7362](https://github.com/Xlovlhj/Tongji-ProjectClass/commit/c5c73620cca67f1875212ef36af7bf4147bbd5b0) | 整理运行指南和八篇实验日志，修复项目书与实验凭据链接 | 新增 12、修改 17、移动 1 |
| 8 | [22b3b17](https://github.com/Xlovlhj/Tongji-ProjectClass/commit/22b3b17288faf7daac02cb1310cdb4758c7cdb93) | 将匿名版项目报告作为 project3 首页并补齐算法图与数据图 | 新增 46、修改 1 |
| 9 | [本文的提交历史](https://github.com/Xlovlhj/Tongji-ProjectClass/commits/project3/logs/lab_journal/r2026-12-30_project3-github.md) | 记录 project3 的逐笔修改、文件清单及复测结果 | 新增 2、修改 2 |

　　第 9 笔新增本文和逐文件 CSV，并在项目首页与实验日志目录加入入口。CSV 统计到第 8 笔，便于固定复核范围。九笔合计涉及 1,705 个不同文件。项目源码目录共新增 27 个文件、修改 11 个文件，净增加 5,247 行。数值轨迹 CSV 和视频等产物单独保存在 `output/`，共新增 1,587 个文件。

## 二、控制程序的具体变化

### 1. 起步、转向与停车

　　原控制器为避免低速原地踏步，超过门槛就直接给出较大的非零指令。新版[步态控制器](../../scripts/go1_policy.py)读取期望前进速度与偏航角速度，用连续曲线补偿低速区，每隔 20 ms 更新一次。前进指令每步最多增加 0.017 m/s、减少 0.025 m/s，转向每步最多变化 0.060 rad/s。导航发出保护停车要求时，在策略更新点直接清零。模型权重沿用原版。

　　[单狗任务](../../scripts/dual_mission.py)新增只读评分记录。[运行入口](../../scripts/run_qwen.py)的 `--score-trace` 输出起始姿态和每个物理步的指令、速度、真值位置及瓶身倾角，评分数据留给离线分析。平地试验起步指令最大跳变量从 0.310 降到 0.017 m/s，正常制动最大位移由 1.73 增到 6.28 cm。停车仍要留余量。[正式对照数据](../../output/go1_policy/20261229T065543_784158Z_ramp_101/result.json) · [起停曲线与方法](r2026-12-29_go1-ramp.md)

### 2. 两只 Go1 怎样共享药房、弯道与床位

| 问题 | 实现位置 | 输入、处理与输出 |
| --- | --- | --- |
| 两只狗互相覆盖控制状态 | [独立控制器](../../scripts/fleet_dog.py) · [共享场景](../../scripts/fleet_world.py) | 同一仿真时钟每 2 ms 推进场景。每只狗维护自己的关节、传感器、步态和里程计，分别输出控制量和任务阶段。 |
| 两单争用同一瓶药或工位 | [订单调度](../../scripts/fleet_world.py) | 接收狗号、药品和床位，下单即预留药品。药房交接区按许可进入，缺货或重复占用时拒绝下单。 |
| 窄通道对向相遇 | [通行与间距预测](../../scripts/fleet_routes.py) | 输入位置、航向、速度和资源占用状态，在 0.4 s 范围检查 7 个采样时刻。未获许可时在 H 点等候，预测间距不足 0.05 m 时触发保护。 |
| 普通路点频繁停车 | [路点处理](../../scripts/fleet_world.py) · [导航参数](../../scripts/hospital_nav.py) | 在已获许可的路段内，距普通路点 0.105 m 即切换至下一点。交接位、候停位和终点按任务状态停稳。 |
| 送到床前后如何交付 | [床边抓放](../../scripts/bedside.py) | 腕部 RGB-D 定位，依次闭爪、试提、移至柜面、复核和撤臂。调度器取得返航许可后送机器狗回专属待命位。 |

　　双狗使用固定种子 101、已知地图和本地彩色封签识别。单狗十轮使用白色封签、千问选药和在线激光建图。两项实验的结束条件和场景不同，成功数分别统计。[调度设计](r2026-12-25_d2-two-go1.md) · [联调与失败记录](r2026-12-25_d2-fleet-delivery.md) · [同床排队事件](../../output/fleet/20261230T060004_682874Z_fleet_101/result.json)

### 3. 网页控制、终端与录像

　　[双狗服务](../../scripts/fleet_web.py)接收两张独立订单，[调度页面](../../scripts/fleet.html)展示 A、B 的任务阶段、实时地图、计划路线和核验图。刷新页面重新接入当前场景。库存重置和发新订单分别处理。

　　[单狗控制台](../../scripts/ward_console.py)为重复指令创建新编号、运行目录和进程。主页面与独立终端以已接收行数继续读取输出，手动上滚可暂停自动跟随。疑似凭据行会被替换。[录像导出](../../scripts/dual_web.py)按仿真时间生成 MP4 和离线网页，异常时保留已采集的片段。[两次相同指令的核对结果](r2026-12-30_live-console.md)

### 4. 十轮统计和拒抓诊断

　　[批量试验](../../scripts/run_d2_trials.py)按订单、床号、种子与障碍配置保存每轮检查点。[试验分析](../../scripts/analyze_d2_trials.py)核对结果摘要、目标药品、装药放行、床位停靠与干预记录。[逐步评分](../../scripts/analysis/stats_single_ramp_ten.py)读取运动轨迹，对照同种子订单。装药率与整单率使用全部十单，放行后送达率只统计进入导航的订单。

　　[选药校验](../../scripts/qwen_select.py)保留可解析但未通过检查的回复和拒绝原因。[种子 3770 复测](r2026-12-29_qwen-3770.md)保留 9 份模型原文、4 份终端摘要。第 14 次写入失败，无法核实。原第 6 轮只留下拒绝状态，同图复测中出现的同类重复仅作为可能原因，原实验仍计一次中止。

## 三、发布时实际做了哪些验证

| 验证 | 本次结果 | 可查记录 |
| --- | --- | --- |
| 测试发现 | 共 169 项，167 项通过，2 项按测试条件跳过。后两项分别在下列专项中运行 | [完整测试日志](../../output/fleet/20261230T064623_343300Z_fleet_101/public/tests.log) |
| RGB-D 托筐相机 | 4 项通过，含移动托筐及传感器异常 | [相机日志](../../output/fleet/20261230T064623_343300Z_fleet_101/public/tray.log) |
| 完整双狗配送 | 7 项通过，含控制隔离、通行和完整两单。两狗均通过试提、上柜及归位断言 | [专项日志](../../output/fleet/20261230T064623_343300Z_fleet_101/public/delivery.log) · [事件](../../output/fleet/20261230T064623_343300Z_fleet_101/result.json) · [轨迹](../../output/fleet/20261230T064623_343300Z_fleet_101/trajectory.csv) |
| 十轮离线复算 | 三个批次 30 份结果摘要一致，重算的 35 个 CSV 与 JSON 同存档逐字节相同 | [解析步态](r2026-12-25_d2-ten-seeds.md) · [原预训练版](r2026-12-25_d2-pretrained-ten.md) · [速度斜坡版](r2026-12-29_d2-single-ramp-ten.md) |
| 新版单狗 | 9/10 送达，放行后 9/9，成功订单平均 84.04 s。复核 263,950 个物理步和 580 次行进及到站验货 | [逐轮明细](../../output/dual_benchmark/20261229T071442_413410Z_D2_ten/汇总分析/09_附录B单狗十轮记录.csv) · [运动评分](../../output/dual_benchmark/20261229T071442_413410Z_D2_ten/汇总分析/11_单狗逐步复核.csv) |
| 控制台回放 | 两个测试进程生成 773 帧与 78 帧视频。两轮各自的磁盘日志、主页面和独立终端文本一致 | [检查结果](../../output/dual_console/20261230_live_check/checks.json) |

　　本次复测在 A 接单 14.6 s 后给 B 发单。A、B 分别在仿真时刻 125.726 s 和 169.332 s 上柜，229.578 s 和 303.194 s 归位。从 A 于 0.400 s 接单计起，两单用时 302.794 s。复测轨迹与 [12 月 29 日同配置轨迹](../../output/fleet/20261229T065835_592454Z_fleet_101/trajectory.csv)逐字节一致。此轮为相同配置回归，未追加到报告的对照样本。

　　对公开材料另做隔离复算。双狗归档中 11 次运行的 23 单具备柜面相机记录，均通过事件、轨迹与柜面核验。12 月 25 日早期的 `032300` 和 `032304` 两次运行合计 4 单，缺少 `cabinet_view` 字段，只核对了轨迹、抓放、上柜标志与返航。步态对照采用 `065543` 的两组 401 个采样点，较早的 `065508` 两份控制序列相同，未用于前后比较。

## 四、复查命令与公开范围

　　在仓库根目录运行以下命令可重做发布时的本地测试。完整双单会新建一个仿真目录。本次验证没有新发起千问请求。

```bash
python3 project_env.py run -m unittest discover -s scripts -p 'test_*.py'
python3 scripts/test_tray_vision.py
python3 scripts/test_fleet.py --delivery
```

　　用下列命令检查本次提交及文件变更。需要查看某个模块时，把最后一行的提交号换为上表中对应的编号。

```bash
git log --reverse --oneline 197873c..22b3b17
git diff --stat 197873c 22b3b17 -- scripts
git show --stat d7f02f5
```

　　分支首页保留模块分工、35 组插图、15 条公式与 12 张编号表。运行和调试说明移至 [GUIDE.md](../../GUIDE.md)。[课程项目书](../../doc/6945340.pdf)移动到 `doc/`，内容未变。更新 59 处旧引用，并将逐轮复核链接指向验货图、选药画面或失败记录。

　　Word、PDF 报告及答辩稿原件、含署名的本地报告生成工具、完整项目压缩包、环境与缓存均留在本地。实验数据按复算需要选取，三批共 30 个完整交互回放和其余逐帧缓存未上传。公开版本提供[十轮复核页](../../output/dual_benchmark/20261229T071442_413410Z_D2_ten/单狗十轮复核_公开版.html)、[载荷对照视频](../../output/dual_benchmark/20261229T071442_413410Z_D2_ten/失败复核/第01轮_前后对照.mp4)和[拒抓短片](../../output/dual_benchmark/20261229T071442_413410Z_D2_ten/失败复核/第06轮_选药中止.mp4)。涉及主机用户名的日志在 `public/` 中使用等长掩码，原文件保留在本地。两张含本机路径的终端截图未收录。
