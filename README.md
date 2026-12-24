# 11M 的策略模型

双臂 PiPER 的单任务 ACT。四项任务共用一套模型结构，各自加载一份权重。策略有 **10,989,134** 个参数，冻结的 ResNet-18 视觉骨干单独加载。

## 成功率

每项任务的三组测试共用 80 个初始场景。回合结束时连续 10 帧达标计为成功，四项任务共 960 回合。

| 任务 | 无外力 | 小幅干扰 | 强干扰 |
| :--- | ---: | ---: | ---: |
| JEPA 积木 | 72.5% | 48.8% | 21.3% |
| 魔方 | 100% | 73.8% | 10.0% |
| 双笔入杯 | 47.5% | 46.3% | 31.3% |
| 左耳机入仓 | 56.3% | 37.5% | 16.3% |
| **总体** | **69.1%** | **51.6%** | **19.7%** |

## 数据与权重

| 任务 | 轨迹数据 | ACT 权重 |
| :--- | :--- | :--- |
| JEPA 积木 | [jepa.h5](https://github.com/rippuzzle/11M-ACT/releases/download/v1.0/jepa.h5) | [jepa.pt](weights/jepa.pt) |
| 魔方 | [cube.h5](https://github.com/rippuzzle/11M-ACT/releases/download/v1.0/cube.h5) | [cube.pt](weights/cube.pt) |
| 双笔入杯 | [pen.h5](https://github.com/rippuzzle/11M-ACT/releases/download/v1.0/pen.h5) | [pen.pt](weights/pen.pt) |
| 左耳机入仓 | [airpods.h5](https://github.com/rippuzzle/11M-ACT/releases/download/v1.0/airpods.h5) | [airpods.pt](weights/airpods.pt) |

每组 800 条 20 Hz 仿真轨迹，按 640 / 80 / 80 划分训练、验证和留出集。HDF5 保存关节状态、动作、监督掩码、场景初态和目标。画面通过仿真环境渲染。上表成功率使用独立打包的[闭环测试集](test/)，其中包含配对初态和固定外力序列。

## 模型与仿真

[ACT](act.py) 输入左腕、顶部、右腕三路 160 × 120 RGB 和 14 维双臂关节状态，每次输出 32 步动作。首次加载时由 torchvision 下载 ResNet-18。

[MuJoCo 环境](sim/)可查看测试场景和回放示范。批量闭环评测使用 NVIDIA GPU 和 CUDA 13。

```bash
pip install -r requirements.txt
python -m sim jepa
python -m sim jepa --data jepa.h5 --index 0
python evaluate.py --task jepa --group clean
python evaluate.py
```

任务名为 `jepa`、`cube`、`pen`、`airpods`。测试组为 `clean`、`mild`、`strong`。
