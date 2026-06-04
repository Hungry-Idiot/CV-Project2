# Autonomous Driving Perception Pipeline

从前置车载摄像头拍摄的数据中检测道路特征：车道边界识别、周围车辆检测与跟踪、实时道路曲率与车辆位置计算。

## 功能概述

| 功能 | 实现方式 | 说明 |
|------|----------|------|
| **车道边界检测** | YOLOP (ONNX Runtime) | 语义分割车道线，ROI 梯形裁剪过滤非路面区域 |
| **车道分析** | 二次多项式拟合 + EMA 时域平滑 | 实时计算道路曲率半径、车辆距左右车道边界的距离 |
| **车辆检测与跟踪** | YOLO11n + ByteTrack | 检测并跟踪前方车辆（car, motorcycle, bus, truck），绘制目标框 |

### 输出面板信息

- 车道宽度（预设 3.7m）
- 车辆距左/右车道线距离（m）
- 车辆偏离车道中心的偏移量（m）
- 当前道路曲率半径（m）

## 项目结构

```
├── src/
│   ├── main.py              # 感知管线主入口
│   ├── config.py            # 集中配置参数
│   ├── lane_detector.py     # YOLOP 预处理、ROI 掩码、车道掩码提取
│   ├── lane_analyzer.py     # 多项式拟合、曲率计算、距离计算、EMA 平滑
│   └── visualizer.py        # 车道叠加、车辆框绘制、信息面板
├── tests/                   # pytest 单元测试 (53 tests)
└── models/                  # 模型文件（需自行下载，见下方说明）
```

## 环境要求

- Python 3.10+
- ONNX Runtime (GPU 推荐)
- PyTorch + ultralytics
- OpenCV

### 安装依赖

```bash
pip install torch ultralytics onnxruntime-gpu opencv-python numpy
```

> CPU 环境将 `onnxruntime-gpu` 替换为 `onnxruntime`。

## 模型文件

本项目使用两个预训练模型，**不在仓库中分发**，需自行获取：

### 1. YOLO11n — 车辆检测与跟踪

- 文件：`models/yolo11n.pt`
- 大小：约 5.4 MB
- 来源：[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- **代码首次调用 `YOLO("yolo11n.pt")` 时会自动从 ultralytics 服务器下载**，无需手动操作。

### 2. YOLOP — 车道线分割

- 文件：`models/yolop-640-640.onnx`
- 大小：约 35 MB
- 来源：[hustvl/YOLOP](https://github.com/hustvl/YOLOP)
- **需手动下载**：从 [YOLOP Releases](https://github.com/hustvl/YOLOP/releases) 下载 ONNX 格式模型，放置到 `models/` 目录下。

### 目录结构

```
models/
├── yolo11n.pt           # ultralytics 自动下载
└── yolop-640-640.onnx   # 从 YOLOP 官方 Release 下载
```

## 使用方法

```bash
# 1. 将输入视频放在项目根目录，命名 project_video.mp4

# 2. 运行管线
python -m src.main

# 3. 输出视频保存在 outputs/final_output.mp4
```

### 运行测试

```bash
pytest tests/ -v
```

## 技术细节

### 车道检测流程

1. **Letterbox 缩放**：保持宽高比缩放到 640×640，灰色填充
2. **预处理**：ImageNet 归一化 (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
3. **YOLOP 推理**：ONNX Runtime 前向传播，输出车道分割掩码
4. **ROI 裁剪**：梯形掩码过滤天空/非路面区域
5. **后处理**：移除 letterbox 填充，恢复原始分辨率

### 车道分析流程

1. **像素提取**：左右半图分离车道线像素点
2. **多项式拟合**：`x = a·y² + b·y + c` 二次拟合（≥3 个像素点）
3. **曲率计算**：$R = \frac{(1 + (2a_m y_m + b)^2)^{3/2}}{|2a_m|}$
4. **距离计算**：已知车道宽度 3.7m，反算 m/pixel 比例尺
5. **EMA 时域平滑**：$\alpha = 0.3$，抑制帧间抖动

### 配置参数

所有可调参数集中在 `src/config.py`：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `LANE_WIDTH_M` | 3.7 | 车道物理宽度（米） |
| `ROI_TOP_HEIGHT_RATIO` | 0.63 | ROI 梯形顶部高度比例 |
| `SMOOTHING_ALPHA` | 0.3 | EMA 平滑系数 |
| `YOLOP_INPUT_SIZE` | (640, 640) | YOLOP 输入分辨率 |
| `VEHICLE_CLASSES` | (2, 3, 5, 7) | COCO 车辆类别 ID |

## 许可

本项目仅用于学习和研究目的。
