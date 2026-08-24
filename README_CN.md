# Drosophila Sleep-Monitoring Algorithm (FlyTower)

本项目是论文 **《Multidimensional Drosophila phenotyping links lifespan and healthspan responses to candidate geroprotective interventions》** 中关于 **睡眠监控与行为分析（Sleep Classification & Monitoring Algorithm）** 的官方开源实现。

系统基于高通量多孔板（24孔板）录像，结合 **YOLO 目标检测**、**ByteTrack 多目标跟踪算法** 以及 **时空垂直线段聚类（Spatio-temporal Vertical Segment Clustering）**，实现对群养果蝇的高精度自动定位、轨迹追踪、静止与睡眠行为片段识别及死亡判定。

---

## 1. 代码结构与架构说明 (Code Structure)

```text
Drosophila sleep‑monitoring algorithm/
├── count_loop_int8_v3.bat        # Windows 批处理主入口，自动激活 conda 环境并启动处理
├── count_loop_v2.py              # 顶层调度程序：扫描视频文件夹、多GPU/多线程并发分发
├── fly_count_v9-2.py             # 核心处理流水线：YOLO检测 -> 存活/死亡计数 -> 热力图 -> 轨迹分发
├── DetectHole_Sleep.py           # 24孔板检测与网格区域分割 (Grid Segmentation & Well Center Detection)
├── hotmap.py                     # 运动热力图生成、清理与孔内分布统计
├── FastVelocity.py               # 基于 ByteTrack + 卡尔曼滤波的多目标轨迹追踪与速度计算
├── SleepMonitor.py               # 核心睡眠判定算法：3D时空点云构建与垂直静止线段聚类
├── SleepMain_v1.py               # 睡眠批处理多线程入口，遍历各通道子目录
├── AnlySleep_v3.py               # 最终睡眠数据统计与 Excel 汇总报告生成
├── FlyVelocity.py                # 轨迹向量解析与基础运动学距离计算
├── FlyVelocityVisualization_v3.py# 轨迹向量读写与可视化工具
└── requirements.txt              # 运行环境依赖包清单
```

### 算法处理流程 (Pipeline Overview)

```mermaid
flowchart TD
    A[输入视频 .avi / .mp4] --> B[count_loop_v2.py 多GPU/多线程分发]
    B --> C[fly_count_v9-2.py]
    C --> D[YOLO TensorRT 检测果蝇坐标]
    C --> E[DetectHole_Sleep.py: 24孔分割]
    C --> F[hotmap.py: 热力图与死亡果蝇判定]
    C --> G[FastVelocity.py: ByteTrack 轨迹追踪]
    G --> H[SleepMonitor.py: 时空静止线段提取]
    H --> I[SleepMain_v1.py & AnlySleep_v3.py]
    I --> J[输出最终 sleep_result.xlsx 报表]
```

---

## 2. 环境配置与依赖安装 (Environment Setup)

### 2.1 Python 环境与 CUDA 支持
- **推荐 Python 版本**：Python 3.12 (或 3.10+)
- **GPU 与 CUDA 支持**：建议配备 NVIDIA GPU（CUDA 12.6+，如 RTX 3080/4080/4090 或 A100/A800）

### 2.2 快速安装方式
如果你使用 Conda，可以创建并激活环境：
```bash
conda create -n y11 python=3.12 -y
conda activate y11
```

一键安装所需依赖库：
```bash
pip install -r requirements.txt
```

> **注意 (FFmpeg 安装)**：
> 程序依赖 `ffmpeg` 解析与读取视频帧。请确保系统中已安装 FFmpeg 并且将其 `bin` 路径添加到系统环境变量 `PATH` 中。
> 在 Windows 下可以通过下载解压 [FFmpeg Builds](https://www.gyan.dev/ffmpeg/builds/) 并配置环境变量。

---

## 3. 模型权重与参考数据下载 (Download Weights & Sample Videos)

### 3.1 YOLO 检测模型权重 (best_half16.engine)
- **文件名称**：`best_half16.engine`（TensorRT FP16 加速引擎）
- **下载链接**：[https://pan.baidu.com/s/1xwxmiprfeXQhKjDKYAoXLw?pwd=s6gw](https://pan.baidu.com/s/1xwxmiprfeXQhKjDKYAoXLw?pwd=s6gw) （提取码: `s6gw`）
- **存放路径**：下载后请放置在权重目录，例如 `D:/fly/y11train4/weights/best_half16.engine`（或在 `fly_count_v9-2.py` 第 110 行修改对应的模型路径）。

### 3.2 参考测试视频 (Sample Dataset)
- **下载链接**：[https://pan.baidu.com/s/1MSbplhbB56KR_zthftvDqg?pwd=mu6j](https://pan.baidu.com/s/1MSbplhbB56KR_zthftvDqg?pwd=mu6j) （提取码: `mu6j`）

---

## 4. 程序使用与运行方法 (Usage)

### 方法 1：一键批处理运行 (Windows)
1. 打开 `count_loop_int8_v3.bat`，修改输入视频所在的文件夹目录路径：
   ```bat
   @echo off
   set dir=F:\20260114

   cd /d D:\fly\sleep_v4\Drosophila sleep‑monitoring algorithm
   call C:\ProgramData\anaconda3\Scripts\activate y11
   python count_loop_v2.py %dir%
   ```
2. 双击运行 `count_loop_int8_v3.bat` 或在终端中执行。

### 方法 2：命令行手动执行
在激活好的 Conda 环境中执行：
```bash
python count_loop_v2.py /path/to/your/video_folder
```

程序会自动检测当前机器可用的 GPU 数量，并采用多线程调度并发处理文件夹下的所有 `.avi` / `.mp4` 视频文件。

---

## 5. 算法核心原理与判定标准 (Algorithm Criteria)

1. **果蝇静止判定 (Resting State)**：
   - 在连续帧之间，果蝇质心位移 $< 3\text{ pixels}$ 时判定为处于静止状态。
2. **睡眠片段定义 (Sleep Episode / Bout)**：
   - 当静止状态连续维持超过 5 分钟（即 $\ge 300\text{ s}$，在 10 fps 下对应 $\ge 3000\text{ 帧}$），被判定为一个有效睡眠片段（Sleep Episode）。
3. **死亡判定 (Mortality Criteria)**：
   - 静止时间超过观测总时长的 80%（或连续静止帧数大于 15000 帧）的目标被标记为死亡（Dead）。
4. **多目标追踪 (Tracking & Association)**：
   - 使用卡尔曼滤波（Kalman Filter）结合匈牙利算法（Hungarian Matching）及两阶段级联匹配（ByteTrack 策略），在果蝇相互遮挡和交叉时保持个体 ID 的连续性。

---

## 6. 最终输出结果说明 (Output Interpretation)

程序运行完成后，会在视频根目录以及 `sleep/` 子目录下生成以下分析文件：

### 6.1 `sleep_result.xlsx`（综合睡眠统计汇总表）
这是最核心的统计报表，包含整板与每个独立孔（Well 0 ~ 23）的量化指标：
- **`all num`**：检测到的总果蝇数量（众数估计）。
- **`alive num`**：存活果蝇数量（$\text{all\_num} - \text{dead\_num}$）。
- **`segments num`**：检测到的总有效睡眠片段数（Sleep Bouts）。
- **`sleep num`**：发生过睡眠行为的果蝇个体数。
- **`ave_sleeptime(all alive)`**：**相对所有存活果蝇的平均睡眠时长（单位：分钟/小时）**。
- **`std_val(all alive)`**：存活果蝇睡眠时长的标准差。
- **`ave_sleeptime(all sleep)`**：仅针对发生睡眠果蝇的平均睡眠时长。
- **`0_num` ~ `23_num`**：第 0 至第 23 号孔内各自的果蝇数、死亡数、睡眠数及分孔睡眠均值。

### 6.2 过程数据文件
- **`*.csv` / `*_Path/*.csv`**：每帧果蝇坐标及个体追踪轨迹点集合。
- **`*.npz` / `*.mat`**：包含运动热力图矩阵（`hot_mat`）、检测坐标（`x`, `y`）、孔中心坐标（`cell_centers`）及半径（`radius`）。
- **`sleep/*_Path/seg/*.csv`**：提取出的每一个时空垂直静止线段（`segment_id`, `start_frame`, `end_frame`, `length`）。
- **`*.xlsx`（单视频）**：记录当前视频的果蝇总数（`all number`）、死亡数（`dead number`）和平均运动距离（`activate ave dist`）。
