# 森林火灾火焰与烟雾检测系统

基于 YOLOv7 的目标检测项目：从视频抽帧、labelme 标注到模型训练与评估，并把全流程封装为一个 PyQt5 桌面工具——输入任意视频即可完成抽帧、标注、数据集转换、训练、测试与检测视频导出。

![界面总览](docs/images/ui-main.png)

## 功能特性

- **一键式流程**：左侧 9 个功能按实践流程分组，任意顺序可重入
- **任意视频输入**：支持 mp4/avi/mov/mkv/flv，不依赖固定文件名
- **数据集流水线**：labelme json → VOC xml，自动划分 train/val/test 并跳过未标注图像
- **内置 labelme 启动**：定位到数据集目录，关闭后自动统计标注进度；启动前校验 `imagePath` 一致性
- **训练与续训**：独立控制台启动训练不阻塞界面；支持从 `last_epoch_weights.pth` + `Init_Epoch` 断点续训
- **评估可视化**：mAP / F1 / Recall / Precision 曲线轮播查看
- **检测出图**：单张检测与视频逐帧检测（QTimer 调度，界面不卡死）

![检测效果](docs/images/ui-detect.png)

## 数据集

| 项 | 值 |
|---|---|
| 类别 | 2 类：fire（火焰）、smoke（烟雾） |
| 规模 | 311 张图像（1280×720），899 个标注框（fire 512、smoke 387） |
| 划分 | 训练 251 / 验证 28 / 测试 32（8:1:1，测试集与训练集无重叠） |
| 来源 | 单段森林火灾视频按每 20 帧抽 1 张，labelme 矩形标注 |

> 数据集与权重未包含在仓库中。按下方“快速开始”自行制作，或从 Release 下载训练好的权重。

## 训练结果

在 32 张测试集上的评估（`get_map.py`，IoU 0.5）：

| 类别 | AP@0.5 | AP@0.75 | Precision | Recall | F1 |
|---|---|---|---|---|---|
| fire | 77.83% | 14.99% | 83.33% | 28.85% | 0.43 |
| smoke | 64.34% | 20.09% | 83.33% | 23.81% | 0.37 |
| **mAP** | **71.08%** | 17.54% | — | — | — |

![训练曲线](docs/images/train-loss.png)
![mAP](docs/images/eval-map.png)

**结果说明**

- 100 轮训练（前 30 轮冻结主干），batch 4、输入 640×640、SGD + 余弦退火
- 泛化间隙（val−train）全程为负并收敛到 0 附近，验证 mAP 自第 60 轮起稳定，未出现过拟合
- smoke 类较 fire 低 13.5 点，经“神谕分类”消融确认**不是分类问题**（消融仅 +1.43），而是框回归精度不足：57% 的烟雾框 IoU 落在 0.50~0.75，根源是原图 1280 宽在 640 输入下被压缩

## 环境

```
Python 3.10
torch 2.11.0+cu128 / torchvision 0.26.0+cu128
OpenCV 5.0.0
PyQt5 5.15.2
labelme 6.3.1
NumPy 2.2.6
```

```bash
conda create -n yolo python=3.10
conda activate yolo
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
cd yolov7-practice && pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

字体说明：界面与检测框中文依赖 `yolov7-practice/model_data/simhei.ttf`（商业字体，未随仓库分发）。请从 `C:\Windows\Fonts` 复制 `simhei.ttf` 到该目录，或改用其他中文字体。

## 快速开始

```bash
# 1. 启动界面
python mainForm_todo.py

# 2. 准备权重（二选一）
#    a) 自行训练：界面点「开始训练」，或将 yolov7_weights.pth 放入 yolov7-practice/model_data/
#    b) 直接推理：从 Release 下载 best_epoch_weights.pth 放到 yolov7-practice/logs/

# 3. 命令行推理（不经过界面）
cd yolov7-practice
python predict_todo.py     # 修改 video_path / video_save_path 后运行，导出检测视频
python get_map.py          # 计算测试集 mAP，结果见 map_out/results/
```

## 目录结构

```
practice_deeplearning/
├── mainForm_todo.py          # PyQt5 主界面（约 950 行，9 个功能入口）
├── labelme2voc_todo.py       # labelme json → VOC xml 转换
├── requirements.txt
├── docs/images/              # README 配图
└── yolov7-practice/
    ├── train.py              # 训练（冻结/解冻两阶段 + 余弦退火）
    ├── predict_todo.py       # 图片 / 视频推理与导出
    ├── get_map.py            # mAP 评估与 PR 曲线
    ├── voc_annotation.py     # 生成 2007_train.txt / 2007_val.txt
    ├── kmeans_for_anchors.py # 先验框聚类
    ├── yolo.py               # 推理封装（配置在此）
    ├── nets/                 # YOLOv7 网络结构
    ├── utils/                # 数据加载、损失、NMS、评估
    └── model_data/           # 类别表、anchors、字体（权重需自行下载）
```

## 已知局限

- 数据集来自单段视频，相邻样本仅间隔 0.8 s（实测每张测试图都能在训练集找到 20 帧内的近邻帧），因此 71.08% 的 mAP 反映同场景检测能力，**跨场景泛化需补充多场景数据**
- 仅支持 fire / smoke 两类，扩展类别需修改 `model_data/voc_fire_smoke_classes.txt` 并重训
- 6 GB 显存下 batch 上限为 4，未做剪枝/量化等轻量化处理

## 致谢

网络结构与训练框架基于 [bubbliiiing/yolov7-pytorch](https://github.com/bubbliiiing/yolov7-pytorch)，在其基础上完成了数据集流水线、界面集成与评估改造。实践指导书原文见 [README_guide.md](README_guide.md)。
