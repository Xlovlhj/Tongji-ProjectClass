# 药房的三种教学空瓶

　　三个 GLB 文件取自 Mint 的公开模型页。2026 年 12 月 16 日下载时，三个页面均标明 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。下表的 SHA-256 标识本次下载的原始二进制文件。运行时从本目录读取，无需联网。

| 订单 | 资源页 | 原始模型 | SHA-256 |
| --- | --- | --- | --- |
| red | [Prescription Pill Bottle](https://mint.gg/free-3d-models/prescription-pill-bottle) | [片剂瓶](prescription-pill-bottle.glb) | `26e273b8c0cbf00219149f30bd7f83416adccca7207d09034a9b818826708747` |
| green | [Medicine Syrup Bottle](https://mint.gg/free-3d-models/medicine-syrup-bottle) | [糖浆瓶](medicine-syrup-bottle.glb) | `41a7bc1c27e3d1bca667bcc299b4d84912c071d311e0960e8f8f8204feddb815` |
| blue | [Eye Drops Bottle](https://mint.gg/free-3d-models/eye-drops-bottle) | [滴眼液瓶](eye-drops-bottle.glb) | `99d81577ff63dd3e8f3e1537370b817f53f1b7780a2f6773e73bffcc393f6575` |

## 几何与物理参数

　　[药瓶装配程序](../../scripts/bottles.py)读取原网格、三角面、UV 和漫反射贴图，转换为 MuJoCo 的竖直轴，并分别缩放瓶身直径和总高。片剂瓶的盖沿在装配时收窄，为手指下降留出空间。瓶身新增环绕式 A、B、C 教学标签，顶部新增彩色圆形封签。GLB 原件保持不变。

　　每瓶为一个带自由关节的刚体。两个同轴圆柱分别近似瓶身和上部瓶颈、瓶盖，承担 85% 和 15% 的质量。原点取瓶底中心。尺寸和质量是本组为课堂仿真设定的参数，未对实物测量。仅测试封装空瓶，未模拟液体、开盖和药物内容。

| 药瓶 | 直径 × 总高（mm） | 质量（g） | 直筒段高度（mm） | 夹持中心距瓶底（mm） | 顶面封签直径（mm） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 片剂瓶 | 50 × 73 | 42 | 52 | 33 | 36 |
| 糖浆瓶 | 46 × 91 | 49 | 56 | 35 | 27 |
| 滴眼液瓶 | 40 × 81 | 36 | 50 | 31 | 16 |

## 视觉输入与验证

　　程序处理竖直俯视的 RGB 图像和对齐的光轴深度。按 HSV 颜色、圆形封签直径与覆盖率、瓶高和周围瓶体投影面积筛选目标。将封签像素反投影到相机标定的参考系，沿轴向减去各类瓶顶与夹持带之间的高度差。圆形直筒允许夹爪沿固定水平轴闭合。侧面文字用于辨认展示，算法不读文字。假设目标直立、封签可见且尺寸符合表中配置。

　　药台相机的标定使用世界坐标，随筐相机只使用相对筐底的固定标定。后者还检查深度可用率、内壁余量、额外物体和目标类别。相机观测函数没有仿真物体、物体编号或随机种子参数。

　　从项目根目录执行 `python3 scripts/test_bottles.py --record` 可保存[药瓶视觉单测](../../scripts/test_bottles.py)的结果与展示图。输出中的 `lineup.png` 是专门排放的三瓶合照。筐内单测使用预设初始位置，实际装药表现以整轮交接和配送记录为准。
