# D 组机械臂、夹爪和四足机器人模型

　　新版医院场景选用固定底座 UR5e、Robotiq 2F-85 两指夹爪和宇树 Go1。三个目录都来自 Google DeepMind 的 MuJoCo Menagerie，固定在同一个[上游提交](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26) `526cc497b73413ecd990200b926be9357c6e6b26`。模型目录保留原始 XML、网格、示例场景、变更记录和许可证。

| 设备 | 模型入口 | 独立示例场景 | 来源与许可证 |
| --- | --- | --- | --- |
| Universal Robots UR5e | [ur5e.xml](universal_robots_ur5e/ur5e.xml) | [scene.xml](universal_robots_ur5e/scene.xml) | [上游模型目录](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/universal_robots_ur5e) · [BSD-3-Clause](universal_robots_ur5e/LICENSE) |
| Robotiq 2F-85 | [2f85.xml](robotiq_2f85/2f85.xml) | [scene.xml](robotiq_2f85/scene.xml) | [上游模型目录](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/robotiq_2f85) · [BSD-2-Clause](robotiq_2f85/LICENSE) |
| Unitree Go1 | [go1.xml](unitree_go1/go1.xml) | [scene.xml](unitree_go1/scene.xml) | [上游模型目录](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_go1) · [BSD-3-Clause](unitree_go1/LICENSE) |

　　机械臂和夹爪共计 40 个文件，Go1 共计 11 个文件。下载时逐个校验了该提交的 Git blob 哈希。移动目录时需保持 XML 和相应 `assets/` 的相对位置。机械臂与夹爪由 [station.py](../scripts/station.py) 在 `attachment_site` 装配。

## Go1 模型及控制

　　Go1 的源文件和[下载清单](unitree_go1.manifest.json)随项目保存。从项目根目录运行 `python3 scripts/go1_assets.py` 可离线复核全部 Go1 文件，缺失时再从固定上游下载。发现同名文件哈希不同会停止并显示路径，保留已有文件。运行仿真无需联网。

　　[go1.py](../scripts/go1.py) 在组装时为躯干、四肢、驱动器等增加 `go1_` 前缀，将自由关节命名为 `go1_free`，设定交接区起点，用复合场景复位函数替代单机 `home` 关键帧。膝、髋关节沿用原始站姿角，初始躯干高度 0.289 m。保留上游连杆、惯量、12 个位置执行器及力矩限制。各物体共用工位的椭圆摩擦锥和 `impratio=10`。为了减小负重时足垫压缩，将四只脚的接触参数设为 `solimp=".9 .95 .023 .5 2"`、`solref=".009 1"`。以上调整均发生在内存。自制背筐、瓶座和标记板由 [dispensary.py](../scripts/dispensary.py) 刚性安装在躯干上。

　　双相机配送与网页新任务在放行后使用 [Go1 预训练运动控制](go1_policy/README.md)。权重来自 Google DeepMind 的 MuJoCo Playground，和 Menagerie 的机身模型分别保存。上游运动策略仅负责行走，路径跟踪、速度适配、交接和验货由本项目实现。在项目根运行 `python3 scripts/test_go1.py --gait pretrained` 可单独验证载药行走。

　　历史对照入口与 `--gait analytic` 使用组内编写的平地对角步态控制器。一个步态周期为 0.22 秒，支撑相占 63%，摆动相抬脚目标最大 28 mm。控制器通过三关节逆解和位置、速度反馈设置腿部驱动目标，由足地接触产生运动。没有调用手柄、ONNX 策略或教师整体移动接口。控制参数针对仿真平地和当前背筐负载，实物和楼梯场景未验证。

　　运行 `python3 scripts/test_go1.py` 可独立验证三种药瓶和两间病房的六个载药导航组合。测试在初始条件中将药瓶放入背筐，跳过机械臂抓放。结果写入 `output/go1/<运行编号>/result.json`，与完整配送验收分开统计。

## 历史环境验证

　　2026 年 12 月 11 日在盘内 MuJoCo 3.17.0 环境分别加载了两个模型和各自的示例场景。每次推进 200 步，共 0.400 秒仿真时间。从 UR5e 的 `home` 姿态将肩部第一个关节的控制目标增加 0.25 弧度，实测转动 0.217 弧度。在独立夹爪模型中，将 `fingers_actuator` 设为 255，右侧驱动关节实测转动 0.779 弧度。两项结果用于确认模型资源可加载且执行器响应控制输入。
