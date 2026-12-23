# 全部相机机位的实体外观展示

　　2026-12-18。按用户要求，将当前配送场景中的全部相机位置做成可见的相机外观。完整千问场景实查共 13 台，包含模型自带的 `go1_tracking`。其中 5 台用于感知，8 台用于观察和演示。本次属于组内展示功能维护，没有新增课程验收要求。

　　[相机外观模块](../../scripts/camera_models.py)使用 MuJoCo 的 MjvScene/MjvGeom 创建实心外壳、镜头、指示灯和安装座。固定感知相机有立杆，筐内相机有随动支架。腕部相机沿用原有带质量的外壳。新增几何只加入实时窗口的 user_scn 和展示用渲染场景，不增加物理质量或碰撞，不进入识别、深度定位和激光扫描。每帧从实际 cam_xpos/cam_xmat 计算外观，覆盖 FIXED、TARGETBODY、TRACK、TRACKCOM 模式。机位与标定没有调整，40 米高空俯视相机保持原位置。

　　[原交接显示类](../../scripts/handoff_display.py)已接入相机展示，配送显示类继承该功能。[独立巡检入口](../../scripts/view_cameras.py)在静态场景中支持 N/P 逐台查看和 A 回到总览，窗口关闭时等待后台渲染线程退出。新增外观采用青绿色标识感知相机、橙色标识观察机位。总览使用短名称和编号，完整名称与用途写入机位清单。

```bash
python3 scripts/view_cameras.py --view
python3 scripts/test_camera_models.py
python3 project_env.py run -B -m unittest discover -s scripts -p 'test_qwen_select.py' -v
```

　　[最终预览目录](../../output/environment_check/20261218T024711_466366Z_cameras/)保存全部机位近照、[拼图](../../output/environment_check/20261218T024711_466366Z_cameras/all_cameras.png)与[位置清单](../../output/environment_check/20261218T024711_466366Z_cameras/cameras.json)。所有相机均按原比例绘制，部分观察机位的外壳会在总览中挡住机器人。可以在巡检窗口旋转视角或逐台查看。

![药台、背筐及腕部周围的相机实体外观](../../output/environment_check/20261218T024711_466366Z_cameras/scene_cameras.png)

| 核验 | 实测结果 |
| --- | --- |
| 相机外观测试 | [6 项全部通过](../../scripts/test_camera_models.py)，核对 13 台覆盖、移动后姿态、容量错误、物理参数与状态不变 |
| 原始感知输入 | 添加展示几何后重新取图，RGB 和深度与基线逐像素相同，顶视仍得到 5 个候选，交接 ArUco 定位成功且位置误差不超过 2 mm |
| 千问离线测试 | 原有 8 项全部通过，无 API 调用 |
| 桌面窗口 | 原显示类成功绘制 148 个新增显示几何，巡检窗口 N/P/A 与自动关闭检查退出码为 0 |
| 离线完整配送 | 1 轮通过，81.076 仿真秒，无碰撞、无掉落、人工干预为 0。该轮使用原离线选药入口，无千问请求 |

　　配送命令为 `python3 scripts/run_delivery.py --target blue --bed BED_01 --seed 4601 --video`。[原始结果](../../output/delivery/20261218T024338_119498Z_normal_blue_BED_01_4601/result.json)记录交接 16.926 仿真秒、导航 64.150 仿真秒、实际运行耗时 162.886 秒。[完整录像](../../output/delivery/20261218T024338_119498Z_normal_blue_BED_01_4601/delivery.mp4)包含新增外观。这一轮用于核对展示接入后的抓放与导航，不是对云端识别准确率的新评估。

　　开发中保留了早期预览与失败检查。第一版总览图片被同名机位近照覆盖，随后改用独立文件名。另一版总览观察点被墙遮挡，已移动巡检观察点并缩短标签，原有感知机位保持不变。一次桌面检查缺少脚本搜索路径，另一次在退出时触发原始 MuJoCo 窗口也能复现的渲染线程清理竞争。补全检查路径并等待渲染线程结束后，桌面检查通过。没有修改宿主机或调用付费 API。

　　相关背景见[固定相机单目标分拣](r2026-12-18_fixed-camera-sorting.md)。返回[日志目录](README.md)。
