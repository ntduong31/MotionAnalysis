<div align="center">

# 🌀 Thư Viện Phân Tích Chuyển Động

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Tùy_chọn-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)](LICENSE)

**Engine phân tích chuyển động trung lập phần cứng, không phụ thuộc detector.**

*Phân biệt vật thể **đang di chuyển** với vật thể **tĩnh** trong video — bất kể bạn dùng detector nào.*

[**English**](../README.md) | [**Tiếng Việt**](README_VI.md)

</div>

---

## 📋 Mục Lục

1. [Thư Viện Này Là Gì?](#-thư-viện-này-là-gì)
2. [Tính Năng Chính](#-tính-năng-chính)
3. [Ứng Dụng Thực Tế](#-ứng-dụng-thực-tế)
4. [Kiến Trúc Tổng Quan](#-kiến-trúc-tổng-quan)
5. [Hệ Thống 6-Agent (Chi Tiết)](#-hệ-thống-6-agent-phân-tích-chuyển-động-chi-tiết)
6. [Module Phân Tích Video](#-module-phân-tích-chuyển-động-video)
7. [Bắt Đầu Nhanh](#-bắt-đầu-nhanh)
8. [Tham Chiếu Cấu Hình](#-tham-chiếu-cấu-hình)
9. [Tham Chiếu API](#-tham-chiếu-api)
10. [Benchmark Hiệu Năng](#-benchmark-hiệu-năng)
11. [Cấu Trúc Dự Án](#-cấu-trúc-dự-án)
12. [Hướng Dẫn Tích Hợp](#-hướng-dẫn-tích-hợp)
13. [Xử Lý Sự Cố](#-xử-lý-sự-cố)

---

## 🔭 Thư Viện Này Là Gì?

Thư viện cung cấp **hai engine phân tích chuyển động mạnh mẽ**:

### 1. Phân Loại Chuyển Động Vật Thể
Phân loại các đối tượng được phát hiện thành:
- 🟢 **MOVING (Di chuyển)**: Chuyển động độc lập (drone, xe, người đi bộ)
- 🔴 **STATIC (Tĩnh)**: Đứng yên trong thế giới thực (di chuyển cùng camera)
- 🟡 **UNCERTAIN (Không chắc chắn)**: Chưa đủ bằng chứng để phân loại

### 2. Phân Tích Chuyển Động Video/Camera
Đo lường chuyển động camera:
- **Pan**: Xoay ngang (trái/phải)
- **Tilt**: Xoay dọc (lên/xuống)
- **Zoom**: Phóng to/thu nhỏ
- **Forward**: Di chuyển tiến/lùi (dolly)

---

## ✨ Tính Năng Chính

| Tính Năng | Mô Tả |
|-----------|-------|
| **Không Phụ Thuộc Detector** | Hoạt động với BẤT KỲ detector nào (YOLO, CenterNet, Faster R-CNN, ...) |
| **Trung Lập Phần Cứng** | Tự động phát hiện GPU, chuyển về CPU nếu cần |
| **Hội Đồng 6-Agent** | Nhiều chuyên gia phân tích khác nhau bỏ phiếu quyết định |
| **GPU Optical Flow** | Optical flow tăng tốc CUDA bằng PyTorch |
| **Phân Tích Video** | Profiling chuyển động video đầy đủ với visualization |
| **Điểm Tin Cậy** | Mỗi kết quả đều có confidence và lý do giải thích |
| **Không Phụ Thuộc Detection** | Chỉ phân tích chuyển động thuần túy, không có code detector |

---

## 💡 Ứng Dụng Thực Tế

| Ứng Dụng | Thư Viện Này Giúp Gì |
|----------|---------------------|
| **Phát Hiện Drone/UAV** | Lọc bỏ chim, lá cây, và nhiễu nền khỏi drone thật |
| **Theo Dõi Xe Cộ** | Phân biệt xe đang đỗ với xe đang chạy |
| **Giám Sát An Ninh** | Phát hiện vật thể bất thường di chuyển độc lập trong CCTV |
| **Robot** | Phân biệt chướng ngại vật động với môi trường tĩnh |
| **Phân Tích Thể Thao** | Theo dõi cầu thủ di chuyển vs thiết bị tĩnh |
| **Ổn Định Video** | Đo rung camera cho xử lý hậu kỳ |

---

## 🏗 Kiến Trúc Tổng Quan

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                           ỨNG DỤNG CỦA BẠN                              │
│   ┌─────────────┐                                   ┌─────────────────┐ │
│   │  Detector   │──┬───[ bboxes ]────────────────>──│   Logic Của     │ │
│   │ (YOLO/etc.) │  │                                │     Bạn         │ │
│   └─────────────┘  │                                └────────▲────────┘ │
│                    │                                         │          │
│                    ▼    ┌────────────────────────────────────┘          │
│   ┌─────────────────────┴───────────────────────────────────────────┐   │
│   │                THƯ VIỆN PHÂN TÍCH CHUYỂN ĐỘNG                   │   │
│   │  ┌──────────────────────────────────────────────────────────┐   │   │
│   │  │             MotionAnalyzer.process_frame()               │   │   │
│   │  │                                                          │   │   │
│   │  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │   │   │
│   │  │  │   Camera     │  │   Optical    │  │    Track     │    │   │   │
│   │  │  │   Motion     │  │    Flow      │  │   Manager    │    │   │   │
│   │  │  │  Estimator   │  │  (GPU/CPU)   │  │              │    │   │   │
│   │  │  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘    │   │   │
│   │  │         │                 │                 │            │   │   │
│   │  │         ▼                 ▼                 ▼            │   │   │
│   │  │  ┌───────────────────────────────────────────────────┐   │   │   │
│   │  │  │            HỆ THỐNG PHÂN TÍCH 6-AGENT             │   │   │   │
│   │  │  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐  │   │   │   │
│   │  │  │  │  Ego-   │ │ Far-    │ │Temporal │ │ Local   │  │   │   │   │
│   │  │  │  │ Motion  │ │ Field   │ │         │ │  Flow   │  │   │   │   │
│   │  │  │  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘  │   │   │   │
│   │  │  │       │           │           │           │       │   │   │   │
│   │  │  │       └───────────┴─────┬─────┴───────────┘       │   │   │   │
│   │  │  │                         ▼                         │   │   │   │
│   │  │  │                  ┌────────────┐                   │   │   │   │
│   │  │  │                  │  VERIFIER  │                   │   │   │   │
│   │  │  │                  │ (Thẩm Phán)│                   │   │   │   │
│   │  │  │                  └─────┬──────┘                   │   │   │   │
│   │  │  └────────────────────────┼──────────────────────────┘   │   │   │
│   │  │                           ▼                              │   │   │
│   │  │                   [ MotionVerdict ]                      │   │   │
│   │  └──────────────────────────────────────────────────────────┘   │   │
│   └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🧠 Hệ Thống 6-Agent Phân Tích Chuyển Động (Chi Tiết)

Khác với phương pháp "trừ nền" (background subtraction) truyền thống, thư viện này sử dụng **hội đồng gồm 6 agent chuyên biệt**, mỗi agent phân tích các tín hiệu chuyển động khác nhau. Phân loại cuối cùng được quyết định bằng **bỏ phiếu có trọng số**.

### Agent 1: 📋 Planner (Điều Phối Viên)

**Vai trò**: Quản lý vòng đời phân tích và phân bổ tài nguyên.

**Logic**:
- Quyết định *khi nào* kích hoạt phân tích đắt tiền (chỉ với track > `min_track_length` frames)
- Phân bổ tài nguyên GPU cho tính toán flow
- Thu thập và định tuyến dữ liệu đến các agent khác

**Tại sao quan trọng**: Tránh lãng phí tính toán cho nhiễu hoặc track quá ngắn.

---

### Agent 2: 📷 Ego-Motion & Inertial Analyst (Chuyên Gia Quán Tính)

**Vai trò**: Phân biệt "Chuyển động Camera" với "Chuyển động Vật thể" sử dụng vật lý.

**Đầu vào**:
- Lịch sử vận tốc/gia tốc của vật thể
- Vận tốc/gia tốc camera (từ homography)

**Phương pháp**:

1. **Tương quan Vận tốc**: Tính hệ số Pearson giữa vận tốc vật thể và camera
   - Nếu `correlation > 0.8`, vật thể có thể TĨNH (di chuyển cùng camera)
   - Vật thể độc lập có pattern vận tốc không tương quan

2. **Độ lệch Gia tốc**: So sánh gia tốc vật thể với gia tốc camera
   - Vật thể tĩnh: `a_object ≈ a_camera`
   - Vật thể di chuyển: Có nguồn động lực riêng, nên `a_object ≠ a_camera`

3. **Phân tích Jerk**: Đo tốc độ thay đổi gia tốc
   - Vật thể tự đẩy có pattern jerk đặc trưng

**Đầu ra**:
```python
InertialAnalysis(
    camera_velocity_correlation=0.85,  # Cao = có thể tĩnh
    acceleration_deviation=2.3,         # Cao = có thể di chuyển
    jerk_deviation=0.8,
    inertial_anomaly_score=0.65        # Điểm cuối [0, 1]
)
```

**Tại sao quan trọng**: Kể cả khi vật thể tạm thời khớp vận tốc camera (ví dụ: bay song song), gia tốc sẽ khác vì nó có nguồn năng lượng riêng.

---

### Agent 3: 🔭 Far-Field Geometry Analyst (Chuyên Gia Hình Học Xa)

**Vai trò**: Sử dụng "bầu trời" (nền xa) làm tham chiếu xoay thuần túy.

**Lý thuyết**:
- Vật thể ở vô cực chỉ trải nghiệm **xoay + zoom** từ chuyển động camera, không có parallax
- Nếu dự đoán được vị trí vật thể tĩnh *nên ở đâu* dựa trên far-field, ta có thể phát hiện độ trôi

**Phương pháp**:
1. Trích xuất đặc trưng ORB từ 20% phía trên khung hình (giả lập bầu trời/chân trời)
2. Tính homography chỉ sử dụng đặc trưng far-field
3. Với mỗi vật thể được theo dõi:
   - Dự đoán vị trí sử dụng far-field homography
   - So sánh với vị trí thực tế
   - `drift = |dự đoán - thực tế|`

**Đầu ra**:
```python
FarFieldAnalysis(
    far_field_available=True,
    cumulative_drift=45.2,      # Pixels trôi so với dự đoán
    far_field_consistency=0.3   # Thấp = vật thể đang di chuyển độc lập
)
```

**Tại sao quan trọng**: Cung cấp tham chiếu "sự thật" độc lập với vật thể tiền cảnh.

---

### Agent 4: ⏳ Temporal Analyst (Chuyên Gia Thời Gian)

**Vai trò**: Phân tích vật lý quỹ đạo qua cửa sổ thời gian dài.

**Phương pháp**:

1. **Phát hiện Vi gián đoạn (Micro-Discontinuity)**
   - Quỹ đạo giật cục thường chỉ ra nhiễu tracking trên vật thể tĩnh (lá cây, phản xạ)
   - Vật thể di chuyển thật có quỹ đạo mượt mà, có mục đích do quán tính

2. **Phân tích Độ cong**
   - Tính độ cong quỹ đạo tại mỗi điểm
   - Vật thể tĩnh có độ cong khớp với chuyển động camera
   - Vật thể bay có thể có các lượt rẽ độc lập

3. **Tương quan Size-Zoom**
   - Nếu kích thước vật thể thay đổi đúng với zoom camera → TĨNH
   - Nếu kích thước thay đổi độc lập → DI CHUYỂN (đang đến gần/rời xa)

**Đầu ra**:
```python
TemporalAnalysis(
    trajectory_length=45,
    size_zoom_correlation=0.92,    # Cao = có thể tĩnh
    micro_discontinuity_count=12,  # Cao = có thể là nhiễu tracking
    temporal_anomaly_score=0.4
)
```

**Tại sao quan trọng**: Ràng buộc dựa trên vật lý bắt được các trường hợp phân tích từng frame bỏ lỡ.

---

### Agent 5: 🌊 Local Flow & Shape Analyst (Chuyên Gia Luồng Quang)

**Vai trò**: Làm việc nặng — so sánh pattern optical flow bên trong và bên ngoài bounding box.

**Phương pháp**:
1. Tính optical flow dày đặc (tăng tốc GPU nếu có)
2. Với mỗi bounding box:
   - Trích xuất vector flow bên trong bbox: `F_in`
   - Trích xuất vector flow vùng lân cận xung quanh: `F_out`

3. **Tỷ lệ Độ lớn Flow**:
   ```
   R = mean(|F_in|) / mean(|F_out|)
   ```
   - Nếu `R ≈ 1.0` → Flow vật thể khớp với nền → TĨNH
   - Nếu `R ≠ 1.0` → Vật thể có flow khác → có thể DI CHUYỂN

4. **Chênh lệch Hướng Flow**:
   ```
   θ = angle(mean(F_in), mean(F_out))
   ```
   - Nếu `θ > 20°` → Vật thể di chuyển hướng khác → DI CHUYỂN

5. **Năng lượng Chuyển động Nội bộ**: Phương sai flow bên trong bbox
   - Phương sai cao có thể chỉ ra chuyển động nội bộ (cánh quạt, chân đi)

**Đầu ra**:
```python
LocalFlowAnalysis(
    bbox_flow_magnitude=5.2,
    neighbor_flow_magnitude=4.8,
    flow_magnitude_ratio=1.08,
    flow_direction_diff=8.5,       # độ
    internal_motion_energy=2.3,
    flow_anomaly_score=0.35
)
```

**Tại sao quan trọng**: Optical flow là đo lường trực tiếp nhất của chuyển động ở mức pixel.

---

### Agent 6: ⚖️ Motion Verifier (Thẩm Phán)

**Vai trò**: Tổng hợp tất cả bằng chứng để đưa ra quyết định phân loại cuối cùng.

**Phương pháp: Bỏ phiếu Có Trọng số**

Mỗi agent tạo ra điểm số trong `[0, 1]`. Verifier:

1. **Thu thập điểm**:
   ```
   inertial_score     = 0.65
   far_field_score    = 0.70  (1 - consistency)
   temporal_score     = 0.40
   flow_score         = 0.35
   short_term_score   = 0.55
   ```

2. **Bỏ phiếu**:
   - Điểm > `moving_threshold` (0.5) → Bỏ phiếu DI CHUYỂN
   - Điểm < `static_threshold` (0.3) → Bỏ phiếu TĨNH
   - Ngược lại → Không bỏ phiếu

3. **Đồng thuận**:
   - `moving_count >= min_evidence` (2) → Phân loại DI CHUYỂN
   - `static_count >= 3 VÀ moving_count == 0` → Phân loại TĨNH
   - Ngược lại → KHÔNG CHẮC CHẮN

4. **Tính Độ tin cậy**:
   ```python
   weighted_sum = Σ(weight_i * score_i)
   agreement = max(moving_votes, static_votes) / 4
   confidence = 0.5 * weighted_sum + 0.5 * agreement
   ```

**Trọng số Mặc định**:
| Agent | Trọng số |
|-------|----------|
| Inertial | 25% |
| Far-Field | 20% |
| Temporal | 20% |
| Flow | 25% |
| Short-Term | 10% |

**Đầu ra**:
```python
MotionVerdict(
    classification=MotionClassification.MOVING,
    confidence=0.78,
    evidence={
        "inertial": 0.65,
        "far_field": 0.70,
        "temporal": 0.40,
        "flow": 0.35,
        "short_term": 0.55
    },
    moving_evidence_count=2,
    static_evidence_count=1,
    reasoning="Inertial: 0.65 | FarField drift: 45.2 | [2 votes MOVING]"
)
```

---

## 🎬 Module Phân Tích Chuyển Động Video

Tách biệt với phân loại vật thể, module này phân tích **chuyển động camera tổng thể**.

### Các Loại Chuyển Động Được Phát Hiện

| Loại | Phương Pháp Phát Hiện |
|------|----------------------|
| **Pan** | Dịch ngang → độ (giả sử FOV ~60°) |
| **Tilt** | Dịch dọc → độ |
| **Zoom** | Hệ số scale từ phân rã homography |
| **Forward** | Mở rộng đều từ tâm = di chuyển tiến |
| **Roll** | Góc xoay từ homography |

### Sử Dụng

```python
from video_motion import VideoMotionAnalyzer, VideoMotionVisualizer

# Phân tích
analyzer = VideoMotionAnalyzer(scale=0.5, verbose=True)
report = analyzer.analyze_video("input.mp4")

# In kết quả
print(f"Tổng Pan: {report.total_pan:.1f}°")
print(f"Dominant: {report.dominant_motion}")  # vd: "PAN_LEFT", "ZOOM_IN"

# Tạo output
viz = VideoMotionVisualizer()
viz.generate_video("input.mp4", report, "output_annotated.mp4")
viz.generate_charts(report, "motion_charts.png")
viz.generate_summary_image(report, "summary.png")
```

### Đầu Ra

1. **Video Annotated**: Overlay realtime của pan/tilt/zoom với trajectory
2. **Biểu Đồ Motion**: 4-subplot PNG (pan, tilt, zoom, forward theo thời gian)
3. **Ảnh Summary**: Các metric chính và loại chuyển động dominant

---

## 🚀 Bắt Đầu Nhanh

### Cài Đặt

```bash
# Clone
git clone https://github.com/your-org/motion-analysis-lib.git
cd motion-analysis-lib

# Cài đặt
pip install -r requirements.txt

# Hoặc cài như package
pip install -e .
```

### Phân Loại Chuyển Động Vật Thể Cơ Bản

```python
from motion_core import MotionAnalyzer, MotionConfig

# Khởi tạo (tự phát hiện GPU)
analyzer = MotionAnalyzer(MotionConfig(verbose=True))

# Vòng lặp detection của bạn
for frame in video_frames:
    # Lấy detections từ detector CỦA BẠN
    bboxes = your_detector.detect(frame)  # Nx4: [x1, y1, x2, y2]
    
    # Phân tích chuyển động
    verdicts = analyzer.process_frame(frame, bboxes)
    
    for v in verdicts:
        if v.is_moving:
            print(f"DI CHUYỂN tại {v.bbox} (conf: {v.confidence:.2f})")
            print(f"  Lý do: {v.reasoning}")
```

---

## ⚙️ Tham Chiếu Cấu Hình

```python
from motion_core import MotionConfig

config = MotionConfig(
    # === Phần cứng ===
    use_gpu=True,           # None = tự phát hiện
    device="cuda:0",        # Chuỗi device GPU
    
    # === Optical Flow ===
    flow_scale=0.25,        # Tỷ lệ độ phân giải (0.25 = nhỏ 4x, nhanh hơn)
    flow_backend="auto",    # "auto", "gpu_torch", "cpu_farneback"
    
    # === Ngưỡng Phân loại ===
    min_evidence=2,         # Số phiếu cần cho MOVING (trên 5)
    moving_threshold=0.5,   # Điểm để bỏ phiếu MOVING
    static_threshold=0.3,   # Điểm để bỏ phiếu STATIC
    
    # === Trọng số Agent ===
    weights={
        "inertial": 0.25,
        "far_field": 0.20,
        "temporal": 0.20,
        "flow": 0.25,
        "short_term": 0.10,
    },
    
    # === Cài đặt Track ===
    min_track_length=5,     # Frames trước khi phân tích (khởi động)
    track_history_size=120, # Độ dài lịch sử tối đa
    
    # === Cài đặt Camera ===
    far_field_ratio=0.2,    # 20% trên cho far-field
    residual_threshold=30.0,# Pixels cho phân loại tĩnh
    
    # === Hiệu năng ===
    skip_far_field_rate=3,  # Chạy far-field mỗi N frames
    enable_parallel_agents=True,
    
    # === Debug ===
    verbose=True,
)
```

---

## 📊 Benchmark Hiệu Năng

### Phân Loại Chuyển Động Vật Thể

| Phần Cứng | Độ Phân Giải | FPS | Flow Backend |
|-----------|--------------|-----|--------------|
| RTX 4070 SUPER | 1920x1080 | 44+ | GPU PyTorch |
| RTX 3060 | 1920x1080 | 35+ | GPU PyTorch |
| RTX 2080 Ti | 1920x1080 | 38+ | GPU PyTorch |
| Intel i9-12900K | 1920x1080 | 12 | CPU Farneback |
| Apple M1 Pro | 1920x1080 | 18 | CPU Farneback |

### Phân Tích Chuyển Động Video

| Video | Thời Lượng | Thời Gian Phân Tích | Tạo Output |
|-------|------------|---------------------|------------|
| 1080p @ 30fps | 10s | ~3s | ~8s (có video) |
| 4K @ 30fps | 10s | ~8s | ~15s (có video) |

---

## 📁 Cấu Trúc Dự Án

```
motion_analysis_lib/
├── motion_core/               # 🎯 API CÔNG KHAI
│   ├── __init__.py            # Exports: MotionAnalyzer, MotionVerdict, etc.
│   ├── analyzer.py            # MotionAnalyzer (điểm vào chính)
│   ├── config.py              # MotionConfig dataclass
│   └── verdict.py             # MotionVerdict, MotionClassification
│
├── agents/                    # 🧠 HỆ THỐNG 6-AGENT (nội bộ)
│   ├── ego_motion.py          # Agent 2: Phân tích quán tính
│   ├── far_field.py           # Agent 3: Hình học far-field
│   ├── temporal.py            # Agent 4: Tính nhất quán thời gian
│   ├── local_flow.py          # Agent 5: Pattern flow
│   └── verifier.py            # Agent 6: Thẩm phán
│
├── flow/                      # ⚡ OPTICAL FLOW BACKENDS
│   ├── base.py                # FlowBackend ABC
│   ├── gpu_torch.py           # PyTorch CUDA flow
│   └── cpu_farneback.py       # OpenCV CPU flow
│
├── camera/                    # 📷 CHUYỂN ĐỘNG CAMERA
│   ├── homography.py          # Ước lượng homography
│   └── feature_matcher.py     # FLANN matching
│
├── track/                     # 📍 QUẢN LÝ TRACK
│   └── long_track.py          # LongTrack (lưu trữ lịch sử)
│
├── video_motion/              # 🎬 MODULE PHÂN TÍCH VIDEO
│   ├── analyzer.py            # VideoMotionAnalyzer
│   ├── report.py              # VideoMotionReport, MotionFrame
│   ├── visualizer.py          # Tạo video/chart
│   └── README.md              # Tài liệu module
│
├── examples/                  # 📖 VÍ DỤ
│   ├── simple_integration.py
│   └── analyze_video_motion.py
│
├── README.md                  # Bản tiếng Anh
├── README_VI.md               # File này
├── requirements.txt
├── setup.py
└── LICENSE
```

---

## 🔌 Hướng Dẫn Tích Hợp

### Thay Thế Phân Tích Chuyển Động Hiện Có

```python
# TRƯỚC (code cũ của bạn)
# from your_project.motion import OldMotionAnalyzer
# old_analyzer = OldMotionAnalyzer(...)
# results = old_analyzer.process(frame, detections)

# SAU (sử dụng thư viện này)
from motion_core import MotionAnalyzer, MotionConfig

analyzer = MotionAnalyzer(MotionConfig(use_gpu=True))

for frame in video:
    detections = your_detector.detect(frame)
    verdicts = analyzer.process_frame(frame, detections[:, :4])
    
    # Map lại về format của bạn
    for i, v in enumerate(verdicts):
        detections[i].is_moving = v.is_moving
        detections[i].motion_confidence = v.confidence
```

---

## 🔧 Xử Lý Sự Cố

### GPU Không Được Phát Hiện

```python
from flow.gpu_torch import is_cuda_available
print(f"CUDA available: {is_cuda_available()}")

# Bắt buộc CPU nếu cần
config = MotionConfig(use_gpu=False, flow_backend="cpu_farneback")
```

### Quá Nhiều False Positives (MOVING)

```python
# Tăng ngưỡng bằng chứng
config = MotionConfig(
    min_evidence=3,         # Yêu cầu 3/5 agents thay vì 2/5
    moving_threshold=0.6,   # Thanh cao hơn cho phiếu MOVING
)
```

### Quá Nhiều False Negatives (STATIC)

```python
# Giảm ngưỡng
config = MotionConfig(
    min_evidence=2,
    moving_threshold=0.4,   # Thanh thấp hơn cho phiếu MOVING
    static_threshold=0.4,   # Thanh cao hơn cho phiếu STATIC
)
```

---

## 📜 Giấy Phép

MIT License. Xem [LICENSE](LICENSE) để biết chi tiết.

---

<div align="center">
<i>Xây dựng cho khả năng tái sử dụng. Không giả định detector. Không coupling ứng dụng.</i>
</div>
