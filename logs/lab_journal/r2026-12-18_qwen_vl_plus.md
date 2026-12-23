# 千问 VL-Plus 选药和配送

　　按 Linux 主机日期记录于 2026-12-18。移动硬盘 `/media/xqw/移动硬盘/ProjectClass` 的 `scripts/run_qwen.py` 现默认使用 `qwen3-vl-plus`。可显式加 `--model qwen3.8-flash` 选择此前的模型。失败时不会自动换模型或重试。只发送仿真编号拼图和指令，密钥在终端隐藏输入。

```bash
cd /media/xqw/移动硬盘/ProjectClass
python3 scripts/run_qwen.py --instruction "把滴眼液送到1号床" --seed 4601 --colors blue white red --view
```

## 结果

| 仿真指令 | 选择 | VL-Plus 响应 | Flash 历史响应 |
| --- | --- | ---: | ---: |
| 糖浆到 2 号床 | 1 号 | 1.062 秒 | 1.080 秒 |
| 片剂到 1 号床 | 2 号 | 1.157 秒 | 2.215 秒 |
| 滴眼液到 2 号床 | 3 号 | 0.937 秒 | 1.554 秒 |
| 换色后滴眼液到 1 号床 | 2 号 | 1.253 秒 | 1.965 秒 |

　　前三项在 Windows 端复用了 Flash 实验中的同一张白色封签图片和原指令，只调用模型，三次都匹配预期。第四项在 Linux 上跑完整 MuJoCo 仿真，图片与历史同种子实验逐字节一致，UR5e 选药装筐后，Go1 送达 1 号床，无碰撞、无掉落。仿真耗时 80.644 秒，停靠误差 7.79 厘米，记录复核通过。本轮四次调用共 1,995 tokens，是否付费以百炼账单为准。各指令只测一次，客户端和网络环境也有差异，不能据此判断两模型的长期速度或准确率高低。

　　[同图测试数据](../../output/delivery/20261218T013535_065462Z_normal_blue_BED_01_4601/same_image.json) · [配送输入图](../../output/delivery/20261218T013535_065462Z_normal_blue_BED_01_4601/qwen_input.jpg) · [选药记录](../../output/delivery/20261218T013535_065462Z_normal_blue_BED_01_4601/qwen_decision.json) · [到床画面](../../output/delivery/20261218T013535_065462Z_normal_blue_BED_01_4601/bedside.jpg) · [完整记录](../../output/delivery/20261218T013535_065462Z_normal_blue_BED_01_4601/result.json)

　　回归检查 80 项，79 项通过，默认跳过的渲染检查在单独执行的 `test_tray_vision.py` 中通过。
