# 腕部相机先观察药台，再交给千问选药

　　用户确认将千问输入改为机械臂腕部相机。现在机械臂先转到能看到药台的位置，停稳后拍照，再选择并抓取药瓶。原先图中的 07 QWEN 改标为 07 REFERENCE，千问读取的是 08 WRIST，见[更新后的工位总览](../../output/environment_check/20261218T031644_505207Z_cameras/scene_cameras.png)。相机仍安装在原腕部支架上，观察过程通过关节驱动完成。

　　这次完成一轮真实千问装药交接，以及另一种布局、全白封签下的完整配送。两轮均识别正确、只抬起目标，定位和交接检查通过。对应输出保存在移动盘内，没有人工干预；API Key 继续由现有本地配置自动读取，没有复制或输出凭据。

## 组内实现

　　[课程要求](../../doc/6945340.pdf)中的药品位姿应来自相机。本次在现有 [run_qwen.py](../../scripts/run_qwen.py) 入口中实现以下链路，原离线入口继续使用既有固定相机流程。

```mermaid
flowchart TD
    A[确认四足在交接位停稳] --> B[机械臂移动到药台观察位]
    B --> C[08 WRIST 采集同一帧 RGB 与深度]
    C --> D[深度反投影并分割匿名物体]
    D --> E[在同帧 RGB 中编号]
    E --> F[Qwen 识别各物品并返回目标编号]
    F --> G[腕部深度定位目标 XY 并计算夹持点]
    G --> H[IK 与关节控制器执行抓放]
    H --> I[恢复原停车位并核验装筐]
    I --> J[放行四足导航到指定床位]
```

　　观察位由已知药台工作范围及桌高确定，不按药瓶真实坐标选取。目标光心为世界坐标 `[0, 0.70, 0.65] m`，朝向工作区中点上方 4 cm。机械臂执行约 2 秒移动和 0.18 秒稳定等待。观察阶段把所有药瓶也加入禁止碰撞集合，每个物理步检查交接状态、停靠和接触。失败时记录原因并停止，不进入抓取或导航。观察前保存原停车姿态，装筐后恢复该姿态。

　　腕部拍摄分辨率为 1280 × 960，垂直视场角为 65°。RGB 和深度来自同一腕部视角、同一仿真时刻。对深度像素按内参反投影，再用腕部手眼标定和机械臂正运动学变换到世界坐标。在已知药台范围内分割高于桌面 18 mm 的物体，不读取药瓶名称、ID 或位姿，也不通过颜色或类别尺寸生成候选。候选平面中心由顶部点集在世界 XY 平面的凸包面积质心估算，编号从画面左到右。

　　千问接收带编号的腕部 RGB 图和文字订单，返回每个候选的类别、目标编号与床号。保存的 `qwen_input.jpg` 与实际发送 JPEG 的字节完全一致。原固定斜视相机不再参与当前选药，顶视相机仍用于放药后的桌面物体移除核验，背筐相机仍用于单件落座核验。

　　位置来源有明确边界：抓取 XY 来自腕部深度；抓取 Z 仍采用已知桌高和类别夹持带；夹爪闭合朝向仍为预设方向。Qwen 负责识别与选目标，IK 和关节控制器负责动作。MuJoCo 的关节/末端状态用于正运动学，接触、停靠和让路检查仍读取仿真状态；药瓶真实位置仅用于独立误差评测。这里使用理想仿真 RGB-D 和精确标定，下面的亚毫米误差不代表实物相机精度。

## 实测结果

| 用例 | 真实 Qwen 返回 | 目标 XY 误差 | 交接/配送结果 |
| --- | --- | --- | --- |
| seed 4601，滴眼液，封签蓝/白/红，2 件干扰物 | 5 号 drops；其余为 tablets、syrup、other、other | 0.0903 mm | 20.086 仿真秒完成装筐与交接，只抬起滴眼液 |
| seed 101，糖浆，三种封签均白色，2 件干扰物 | 4 号 syrup；完整分类为 other、tablets、drops、syrup、other | 0.1535 mm | 20.240 秒交接，68.780 秒送达 2 号床；无碰撞、无掉落，只抬起糖浆 |

　　两次 API 耗时分别为 2.102 秒与 2.413 秒，未重试。完整配送离屏运行的实际耗时为 30.570 秒。观察与装药都在原有 30 仿真秒装药超时内完成，无需放宽交接时限。

　　滴眼液用例：[实际 Qwen 输入](../../output/handoff/20261218T031334_924317Z_normal_blue_4601/qwen_input.jpg) · [决策记录](../../output/handoff/20261218T031334_924317Z_normal_blue_4601/qwen_decision.json) · [完整结果](../../output/handoff/20261218T031334_924317Z_normal_blue_4601/result.json)。

　　全白封签糖浆用例：[实际 Qwen 输入](../../output/delivery/20261218T031422_248318Z_normal_green_BED_02_101/qwen_input.jpg) · [原始腕部图](../../output/delivery/20261218T031422_248318Z_normal_green_BED_02_101/pickup_rgb.png) · [标定与采集时刻](../../output/delivery/20261218T031422_248318Z_normal_green_BED_02_101/pickup_calibration.json) · [完整结果](../../output/delivery/20261218T031422_248318Z_normal_green_BED_02_101/result.json) · [配送录像](../../output/delivery/20261218T031422_248318Z_normal_green_BED_02_101/delivery.mp4) · [SLAM 录像](../../output/delivery/20261218T031422_248318Z_normal_green_BED_02_101/slam.mp4)。

## 验证与调试记录

　　共 39 项检查通过：腕部几何 8 项、同帧链路与外参 5 项、千问响应与订单 8 项、本地密钥读取 7 项、相机展示 6 项、配送边界及本轮结果审计 5 项。其中外参测试在三个机械臂姿态下独立对比真实渲染相机，链路测试确认非腕相机在调用 API 前被拒绝，配送结果审计从保存的腕部 RGB、深度和标定重新生成候选并核对坐标。

　　观察位探索中最初尝试的光心 `[0, 0.82, 0.73] m` 未能从原停车姿态求得 IK，未继续执行该路径；改用上面的可达观察位。最终在 seed 4601 与 101 均完成严格禁止药瓶接触的观察验证，见[观察探测记录](../../output/environment_check/20261218T031221_570495Z_wrist_probe/result.json)。

　　另做两轮不调用 API 的运动诊断，按保存图像人工指定候选槽位，用腕部深度位置执行抓取、抬升并放回药台。分别是 [seed 4601 片剂](../../output/environment_check/20261218T031329_407497Z_wrist_probe/result.json)和 [seed 101 糖浆](../../output/environment_check/20261218T031337_365745Z_wrist_probe/result.json)，均通过。结果明确标记人工指定身份的离线诊断，不计入真实千问识别成功数。

## 复现

　　在项目根目录运行下面的命令，自动读取本地 API 配置，打开实时窗口。加 `--handoff-only` 只运行装药交接，加 `--video` 保存录像。

```text
python3 scripts/run_qwen.py --instruction "把糖浆瓶送到2号床" --seed 101 --colors white white white --view
```

　　离线复核本轮结果，不调用 API：

```text
python3 scripts/test_delivery.py --record output/delivery/20261218T031422_248318Z_normal_green_BED_02_101/result.json
```

　　主要实现见 [visual_loading.py](../../scripts/visual_loading.py)、[wrist_sensing.py](../../scripts/wrist_sensing.py)、[qwen_select.py](../../scripts/qwen_select.py) 和 [run_handoff.py](../../scripts/run_handoff.py)。
