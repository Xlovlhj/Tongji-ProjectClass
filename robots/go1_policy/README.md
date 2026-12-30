# Go1 预训练运动控制策略

　　[go1_policy.onnx](go1_policy.onnx) 来自 Google DeepMind 的 [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground/tree/d59156e099a8785dd58fbce2e25a6ee1f7b5800c/mujoco_playground/experimental/sim2sim)，随附上游的 [Apache-2.0 许可证](LICENSE)。存档版本为 `d59156e099a8785dd58fbce2e25a6ee1f7b5800c`。[原始权重](https://github.com/google-deepmind/mujoco_playground/blob/d59156e099a8785dd58fbce2e25a6ee1f7b5800c/mujoco_playground/experimental/sim2sim/onnx/go1_policy.onnx) 保持原样，共 772916 字节。Git 对象编号为 `9169c40b4fb56afddbdea0c79b57231944f3f714`，SHA-256 为 `386cde6a1eac679e2f2a313ade2b395d9f26905b151ee3b019c2c4163d49b6f2`。本项目未重新训练或微调。

　　[本组的部署代码](../../scripts/go1_policy.py) 参考了 Google LLC 的 [play_go1_joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/d59156e099a8785dd58fbce2e25a6ee1f7b5800c/mujoco_playground/experimental/sim2sim/play_go1_joystick.py)（Copyright 2026 Google LLC，Apache-2.0）。本组使用现有的 OpenCV DNN 在本机读取 ONNX 图，将手柄输入接到 SLAM 和 A* 的路径跟踪器上，按关节名从整个配送场景提取四足状态。装药阶段保持交接站姿，放行后才启用策略。模型校验和试推理在调用千问之前完成。校验失败会停下并报错，可用上方原始权重链接核对文件。

## 输入输出

　　每 20 ms 推理一次。网络输入 `obs` 为形状 `[1,48]` 的 float32。网络自身包含观测归一化。关节顺序为右前、左前、右后、左后，每腿依次为髋外展、大腿和小腿。

| 输入下标（从 0 开始） | 观测 | 取值方式 |
| --- | --- | --- |
| 0–2 | 机身局部线速度 | 将原点速度按刚体关系换算到训练时 IMU 的安装点，单位 m/s |
| 3–5 | 机身角速度 | 陀螺仪读数，单位 rad/s |
| 6–8 | 机身坐标系中的重力方向 | 仿真姿态矩阵转置乘世界系向下单位向量 |
| 9–20 | 关节角偏差 | 当前角减训练参考角，单位 rad |
| 21–32 | 关节角速度 | 12 个关节的速度，单位 rad/s |
| 33–44 | 上次动作 | 上一帧网络原始输出，首帧置零 |
| 45–47 | 前进、横移、转向指令 | 导航给出期望运动，横移置零 |

　　输出 `continuous_actions` 为 12 个动作值。依据上游 [home 姿态](https://github.com/google-deepmind/mujoco_playground/blob/d59156e099a8785dd58fbce2e25a6ee1f7b5800c/mujoco_playground/_src/locomotion/go1/xmls/scene_mjx_feetonly_rough_terrain.xml)，右腿参考角为 (0.1, 0.9, −1.8) rad，左腿为 (−0.1, 0.9, −1.8) rad。每个目标角等于参考角加 0.5 乘相应动作值。两次推理之间保持目标，MuJoCo 每 2 ms 推进一步。程序只写 12 路 Go1 关节位置指令，不给躯干施加外力。

## 配送场景的适配

　　按上游 [Go1 关节设置](https://github.com/google-deepmind/mujoco_playground/blob/d59156e099a8785dd58fbce2e25a6ee1f7b5800c/mujoco_playground/_src/locomotion/go1/xmls/go1_mjx_feetonly.xml)，放行时将本轮模型的腿部位置增益设为 35 N·m/rad，关节黏性阻尼设为 0.5 N·m·s/rad。保留本项目的转子惯量、摩擦损失、力矩上限、全身碰撞、背筐和自由药瓶。两套物理环境有差异。该策略只在本项目的平地仿真中验证。

　　单狗和双狗共用同一套速度过渡。把前进请求除以 0.40 m/s、转向幅值除以 0.70 rad/s，再将两者分别限制在 0 至 1，记为 v 和 w。曲线 f(x, b) = (1 + b)x / (1 + bx) 在零点输出零，随输入连续增加。前进目标取 0.40 f(v, 5)，转向幅值目标取 0.70 × 1.35 f(w, 2.5(1 − v)²)，方向沿用原请求。低速补偿帮助机器狗在靠近路点时迈步，直行加速时转向补偿逐渐减弱。

　　每只狗每 20 ms 从自己的上一条指令向目标推进。前进指令每次最多增加 0.017 m/s、减少 0.025 m/s，转向指令每次最多变化 0.060 rad/s。正常停车沿斜坡减速到零。单狗在定位丢失或前方路段未确认时，于下一次策略推理直接给零指令。双狗在同一通行许可内经过普通路点时继续跟踪下一个目标，进站、候停、交接和靠床仍检查实际停稳。上述限值约束策略输入，机身仍随足地接触起伏。详见[速度斜坡实测](../../logs/lab_journal/r2026-12-29_go1-ramp.md)。

　　从项目根目录执行 `python3 scripts/test_go1_policy.py` 检查观测、推理周期、控制边界及启停。执行 `python3 scripts/evaluate_go1_policy.py --clip --web` 可在不访问云端的情况下复现归档选药任务，重新运行抓取、交接和配送，并保存网页回放、关节数据和慢放视频。
