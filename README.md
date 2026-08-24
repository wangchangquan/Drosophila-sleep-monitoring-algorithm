# Drosophila Sleep-Monitoring Algorithm (FlyTower)

This repository contains the official implementation of the **Sleep Classification and Monitoring Algorithm** from the manuscript:  
> **"Multidimensional Drosophila phenotyping links lifespan and healthspan responses to candidate geroprotective interventions"**

The platform is designed for automated, high-throughput phenotyping of group-housed fruit flies (*Drosophila melanogaster*) in 24-well plate assays. By integrating **YOLO object detection**, **ByteTrack multi-target association (Kalman Filter + Hungarian Matching)**, and **spatio-temporal vertical segment clustering**, this framework achieves robust, scalable tracking, sleep bout classification, locomotor quantification, and mortality scoring.

---

## 1. Directory Structure & System Architecture

```text
Drosophila sleep‑monitoring algorithm/
├── count_loop_int8_v3.bat        # Windows batch script for automated environment activation & pipeline launch
├── count_loop_v2.py              # Master dispatcher: Multi-GPU queue allocation & multithreaded directory processing
├── fly_count_v9-2.py             # Main inference pipeline: YOLO detection -> mortality scoring -> heatmaps -> sub-track triggering
├── DetectHole_Sleep.py           # 24-well plate detection, ROI grid segmentation & well-center coordinate calculation
├── hotmap.py                     # Heatmap generation, static noise clearing, and spatial distribution extraction
├── FastVelocity.py               # ByteTrack-based multi-target tracking & windowed velocity calculation
├── SleepMonitor.py               # Core sleep analysis: 3D spatio-temporal point-cloud clustering & resting-segment extraction
├── SleepMain_v1.py               # Parallel processor for sleep subdirectories
├── AnlySleep_v3.py               # Statistical aggregator generating comprehensive sleep analysis spreadsheets
├── FlyVelocity.py                # Trajectory parsing & basic kinematic distance metrics
├── FlyVelocityVisualization_v3.py# Trajectory coordinate I/O and visualization utilities
├── requirements.txt              # Complete Python dependency specifications
├── README.md                     # Documentation (Chinese version)
└── readme-english.md             # Documentation (English version)
```

### Algorithmic Workflow

```mermaid
flowchart TD
    A[Raw Video: .avi / .mp4] --> B[count_loop_v2.py: Multi-GPU & Multithreading Dispatcher]
    B --> C[fly_count_v9-2.py: Video Analysis Pipeline]
    C --> D[YOLO TensorRT: Fly Detection & Coordinates Extraction]
    C --> E[DetectHole_Sleep.py: 24-Well Plate Grid Segmentation]
    C --> F[hotmap.py: Heatmap Accumulation & Mortality Identification]
    C --> G[FastVelocity.py: ByteTrack + Kalman Filter Multi-Fly Tracking]
    G --> H[SleepMonitor.py: 3D Spatio-Temporal Point Cloud Clustering]
    H --> I[SleepMain_v1.py & AnlySleep_v3.py: Statistical Aggregation]
    I --> J[Output: sleep_result.xlsx Final Report]
```

---

## 2. Prerequisites & Environment Setup

### 2.1 Hardware & Environment Requirements
- **Operating System**: Windows 10/11 or Linux
- **Python**: 3.12 (or 3.10+)
- **NVIDIA GPU & CUDA**: CUDA 12.6+ with TensorRT support (e.g., RTX 3080 / 4080 / 4090 or A100 / A800)

### 2.2 Installation via Conda

1. Create and activate the conda environment:
   ```bash
   conda create -n y11 python=3.12 -y
   conda activate y11
   ```

2. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

3. **FFmpeg Setup (Required)**:
   - Ensure `ffmpeg` is installed and accessible via system `PATH`.
   - On Windows, download the latest build from [FFmpeg Builds](https://www.gyan.dev/ffmpeg/builds/) and add the `bin/` directory to your environment variables.

---

## 3. Pretrained Weights & Sample Datasets

### 3.1 YOLO TensorRT Model (`best_half16.engine`)
- **Engine File**: `best_half16.engine` (FP16 TensorRT Engine optimized for 3072×3072 input resolution)
- **Download Link**: [Baidu Netdisk](https://pan.baidu.com/s/1xwxmiprfeXQhKjDKYAoXLw?pwd=s6gw) (Extraction code: `s6gw`)
- **Placement**: Place the downloaded file into your model directory (e.g., `D:/fly/y11train4/weights/best_half16.engine` or update the model path at line 110 in `fly_count_v9-2.py`).

### 3.2 Sample Benchmarking Videos
- **Download Link**: [Baidu Netdisk](https://pan.baidu.com/s/1MSbplhbB56KR_zthftvDqg?pwd=mu6j) (Extraction code: `mu6j`)

---

## 4. Usage & Execution

### Option 1: Automated Windows Batch Script
1. Open `count_loop_int8_v3.bat` in a text editor and specify your target video directory:
   ```bat
   @echo off
   set dir=F:\20260114

   cd /d D:\fly\sleep_v4\Drosophila sleep‑monitoring algorithm
   call C:\ProgramData\anaconda3\Scripts\activate y11
   python count_loop_v2.py %dir%
   ```
2. Double-click or run `count_loop_int8_v3.bat` in the terminal.

### Option 2: Command-Line Interface (CLI)
Within the activated `y11` conda environment:
```bash
python count_loop_v2.py /path/to/target_video_directory
```

The system automatically detects all available NVIDIA GPUs, configures a dynamic worker queue across multiple threads, and processes all `.avi`/`.mp4` recordings concurrently.

---

## 5. Core Algorithmic Principles & Operational Definitions

1. **Resting State Definition**:
   - A fly is classified as *resting* in consecutive frames when its centroid displacement is less than 3 pixels ($\Delta d < 3\text{ pixels}$).
2. **Sleep Episode / Bout Criterion**:
   - Continuous resting episodes lasting $\ge 5\text{ minutes}$ (corresponding to $\ge 3000\text{ consecutive frames}$ at 10 fps) are classified as valid **sleep bouts**, adhering to established standard *Drosophila* sleep metrics.
3. **Mortality Scoring (Dead Fly Identification)**:
   - Targets remaining stationary for more than $80\%$ of the total acquisition duration (or continuous static frames $> 15,000$) are labeled as dead.
4. **ByteTrack-Based Multi-Target Association**:
   - Utilizes a two-stage association strategy with Kalman filter motion prediction and Hungarian matching to preserve individual fly identities across collisions, occlusions, and crossings.

---

## 6. Output File Interpretation

Upon pipeline completion, the following quantitative files are generated in the input directory and the `sleep/` subfolder:

### 6.1 `sleep_result.xlsx` (Primary Output Report)
The primary statistical spreadsheet summarizing population-level and per-well sleep parameters:
- **`video name`**: Identifier of the analyzed video recording.
- **`all num`**: Estimated total number of flies detected across the plate.
- **`alive num`**: Total surviving flies ($\text{all\_num} - \text{dead\_num}$).
- **`segments num`**: Total count of detected valid sleep bouts across all flies.
- **`sleep num`**: Number of individual flies that exhibited at least one sleep bout.
- **`ave_sleeptime(all alive)`**: **Average sleep duration normalized across all surviving flies** (in minutes or hours).
- **`std_val(all alive)`**: Standard deviation of sleep duration among surviving flies.
- **`ave_sleeptime(all sleep)`**: Mean sleep duration computed strictly among sleeping individuals.
- **`std_val(all sleep)`**: Standard deviation of sleep duration among sleeping individuals.
- **`0_num` ~ `23_num` ... `0_ave_alive_sleep` ~ `23_ave_alive_sleep`**: Per-well breakdown metrics for individual wells $0$ through $23$ (fly count, death count, sleep count, bout count, and mean sleep time).

### 6.2 Intermediate & Process Artifacts
- **`*.csv` / `*_Path/*.csv`**: Raw bounding box centroids and continuous tracked trajectories per target.
- **`*.npz` / `*.mat`**: Serialized arrays containing raw motion heatmaps (`hot_mat`), identified static points (`x`, `y`), 24-well center coordinates (`cell_centers`), and radius (`radius`).
- **`sleep/*_Path/seg/*.csv`**: Extracted spatio-temporal vertical line segments (`segment_id`, `start_frame`, `end_frame`, `length`, `point_count`).
- **`*.xlsx` (Per-video summary)**: High-level metric summary reporting total fly count, mortality, and mean locomotor distance.

---

## 7. Citation & License

If you use this algorithm or platform in your research, please cite our corresponding manuscript:
```bibtex
@article{ji2026flytower,
  title={Multidimensional Drosophila phenotyping links lifespan and healthspan responses to candidate geroprotective interventions},
  author={Ji, Xingkun and Wang, Changquan and Liang, Lisha and Lei, Jiajun and Yu, Danyang and Safarova, Ekaterina and Zheng, Huaizheng and Li, Minjie and Huang, Guixia and Zeng, Xinyi and Zhao, Yuepu and Lu, Jiongming and Chen, Fangyi and Zhu, Jian-Kang and Lyu, Yu-Xuan},
  journal={Advanced Science},
  year={2026}
}
```
