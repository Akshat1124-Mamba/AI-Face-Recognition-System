# 🏗️ Deep Technical Architecture & Mathematical Specification
### High-Throughput Edge AI Biometric Platform

---

## 1. Mathematical Specification of the Neural Recognition Space

### 1.1 Vector Space and ArcFace Loss Formulation
The underlying embedding extractor uses an ArcFace (Additive Angular Margin Loss) backbone trained on deep residual networks (ResNet-50 / MobileFaceNet). The embedding function maps an aligned face crop $I \in \mathbb{R}^{112 \times 112 \times 3}$ to a hyperspherical embedding vector:

$$f(I) = \mathbf{e} \in \mathbb{R}^{512}$$

Prior to metric evaluation, all gallery and probe vectors are strictly $L_2$-normalized:

$$\mathbf{v} = \frac{\mathbf{e}}{\|\mathbf{e}\|_2} \quad \implies \quad \|\mathbf{v}\|_2 = 1.0$$

On the unit hypersphere $\mathbb{S}^{511}$, the Euclidean distance directly maps to cosine similarity:

$$d_E^2(\mathbf{u}, \mathbf{v}) = 2(1 - \cos(\theta_{\mathbf{u}, \mathbf{v}})) = 2(1 - \mathbf{u} \cdot \mathbf{v})$$

### 1.2 Sub-Millisecond Vector Search Matrix
For $N$ enrolled employee samples in the active gallery, the system compiles a monolithic float32 tensor:

$$M \in \mathbb{R}^{N \times 512}$$

When an input frame arrives with $K$ detected faces, the probe vectors are batched into $P \in \mathbb{R}^{K \times 512}$. Similarity computation across the entire facility database evaluates as a single highly-optimized BLAS Level-3 GEMM (General Matrix Multiply) call:

$$S = P \times M^T \in \mathbb{R}^{K \times N}$$

### 1.3 Centroid Verification & Anti-Drift Protection
To prevent identity drift caused by extreme illumination changes, the system maintains a running class centroid $\bar{\mathbf{c}}_j$ for each employee $j$ holding $n_j$ active samples:

$$\bar{\mathbf{c}}_j = \frac{\sum_{i=1}^{n_j} \mathbf{v}_{j, i}}{\left\|\sum_{i=1}^{n_j} \mathbf{v}_{j, i}\right\|_2}$$

A candidate match to employee $j$ is approved if and only if both the top-1 sample similarity and the centroid projection clear the adaptive margin:

$$\begin{cases}
\max_{i} (\mathbf{v}_{\text{probe}} \cdot \mathbf{v}_{j, i}) \ge \tau_{\text{threshold}} \\
\mathbf{v}_{\text{probe}} \cdot \bar{\mathbf{c}}_j \ge (\tau_{\text{threshold}} - 0.12) \\
\text{Top}_1 - \text{Top}_2 \ge \text{MARGIN}_{\text{inter-class}} \quad (0.05)
\end{cases}$$

---

## 2. Ingestion Pipeline & Hardware Concurrency

```
RTSP Feed (H.264 / 1080p @ 25 FPS)
   │
   ▼
[FrameGrabber Thread]
   │  • Ring Buffer: Capacity = 1 (Zero latency, stale frame drop)
   │  • Protocol: TCP (Drop UDP packet artifacts)
   │  • Decode Corruption Filter (Detect truncated NAL units)
   ▼
[Quality Gate]
   │  • Laplacian Variance: Blur threshold >= 50.0
   │  • Minimum Face Bounding Box: 30x30 pixels
   │  • Pose Estimation Gate: |Yaw| <= 75°, |Pitch| <= 75°
   ▼
[Multi-Camera Concurrency Semaphore]
   │  • _AI_SEMAPHORE.acquire(timeout = 0.6s)
   │  • Max Concurrent Sessions = 2
   │  • Fresh Frame Re-read on Lock Acquisition
   ▼
[Inference Worker]
   │  • SCRFD 10G Detection & 5-point Keypoint Alignment
   │  • ArcFace 512-D ONNX Runtime Engine (Intra-op threads = 6)
   ▼
[FaceTracker Stabilization]
   │  • Spatial IOU matching across consecutive frames
   │  • Track Confirmation State Machine (TENTATIVE -> CONFIRMED)
   ▼
[Celery / Redis Asynchronous Dispatch]
   • Non-blocking QueueHandler logging
   • Worker Debounce: 5.0 seconds per employee
   • Database Write: Non-blocking atomic transaction
```

---

## 3. High-Throughput Edge Benchmarking

Comparative analysis conducted on an Intel Xeon 8-Core industrial edge server:

| Benchmark Variable | Multi-Camera Contention (Legacy) | Single-Camera Pipeline (Optimized) |
| :--- | :---: | :---: |
| **Active Video Streams** | 2 Streams (In + Out) | 1 Dedicated Stream (In) |
| **Frame Processing Latency** | 208.3 ms / frame | **101.9 ms / frame** |
| **Effective Ingestion FPS** | 4.80 FPS | **9.81 FPS (+104%)** |
| **Pedestrian Transit Window** | ~1.2 seconds | ~1.2 seconds |
| **Frames Captured per Passing Worker** | 4 to 6 frames | **12 to 18 frames** |
| **Morning Rush Recognition Accuracy** | 57.5% – 70.5% | **94.0% (Screen 2 Live)** |
| **Redis Queue Latency** | 120 ms – 350 ms | **< 2 ms** |

---

## 4. Biometric Privacy & Data Governance (DPDP / GDPR)

The platform strictly complies with modern data privacy frameworks (Digital Personal Data Protection Act & GDPR):

```
+-----------------------------------------------------------------------------------+
|                           BIOMETRIC DATA PROTECTION MODEL                         |
+-----------------------------------------------------------------------------------+
| 1. Non-Reversible Embeddings: Raw face vectors cannot reconstruct photo images.   |
| 2. BinaryField Storage: Raw float32 IEEE 754 byte array (no plain-text leakage).  |
| 3. Instant Consent Revocation: Calling withdraw_biometric_consent() purges        |
|    all gallery samples, sets is_trained=False, and logs audit timestamps.        |
| 4. Ephemeral Video Feeds: Surveillance video is decoded in RAM and never saved to |
|    disk. Only confirmed attendance crop thumbnails are audited.                   |
+-----------------------------------------------------------------------------------+
```
