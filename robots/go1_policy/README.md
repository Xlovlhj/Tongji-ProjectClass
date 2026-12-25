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

　　导航每 10 ms 计算期望前进速度和转向角速度。针对接近路点时低速停滞，前进请求超过 0.06 m/s 后，策略输入下限取 0.31 m/s，上限取 0.40 m/s。转向指令放大 1.35 倍，原地转向且原始角速度绝对值超过 0.25 rad/s 时，输入幅值至少为 0.93 rad/s。零指令保持为零。这些是本组设置的手柄指令映射，实际速度取决于足地接触。到站仍由 SLAM 位置、速度计、陀螺仪与背筐相机共同判定。

　　从项目根目录执行 `python3 scripts/test_go1_policy.py` 检查观测、推理周期、控制边界及启停。执行 `python3 scripts/evaluate_go1_policy.py --clip --web` 可在不访问云端的情况下复现归档选药任务，重新运行抓取、交接和配送，并保存网页回放、关节数据和慢放视频。
