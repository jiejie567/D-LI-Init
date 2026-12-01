# Dynamic Initialization V2: Real-World Multi-Dataset Benchmark Report

This document summarizes the **Dynamic Initialization V2** algorithm implemented on branch `feat/dynamic-init-v2` (while keeping `main` cleanly at the published IEEE/ASME T-MECH 2025 bug-fixed release `460d39c`) and reports the complete **64-clip, 4-protocol (896 total runs)** evaluation across **6 public/real-world datasets, 6 distinct LiDARs, and 4 robotic platforms**.

> [!NOTE]
> Section 3 reports open-loop initialization accuracy measured by the standalone C++17 offline evaluator ([tools/eval_dynamic_init.cpp](../tools/eval_dynamic_init.cpp)) across 64 clips, while Section 5 reports end-to-end live ROS 1 closed-loop full-sequence trajectory ATE (`d-li-init:noetic`) running the integrated `lidar_imu_init` node ([src/laserMapping.cpp](../src/laserMapping.cpp), [src/IMU_Processing.hpp](../src/IMU_Processing.hpp)). `Dynamic_init_v2.hpp` and its unit tests ([tests/test_dynamic_init_v2_math.cpp](../tests/test_dynamic_init_v2_math.cpp)) compile cleanly under C++14/17 across macOS, ROS 1 Noetic (`d-li-init:noetic`), and Ubuntu 24.04 x86\_64. Publication-ready IEEEtran LaTeX tables are generated directly into [docs/paper_tables.tex](paper_tables.tex).

---

## 1. Architecture & Proposed Improvements

1. **Improvement 1 — 2nd-Order Analytical Intra-Scan IMU Motion Compensation (`IntraScanImuTrajectory`)**
   - Replaces constant-velocity deskewing in Pass 0 with zero-mean nonlinear acceleration deviation integration inside each scan, and applies full inertial-frame ballistic compensation $(\Delta p, \Delta v)$ from Pass 1 onward.
   - Performs first-frame (Scan 0) self-undistortion once initial kinematics converge.
2. **Improvement 2 — Schur-Complement + Spherical QCQP Gravity + Gaussian MAP $b_a$ (`solveSphericalQCQP`, `solveQCQPAndMAP`)**
   - Eliminates per-frame velocities $v_k$ via Schur complement into a compact system on $(g, b_a)$.
   - Solves exact globally optimal $\|g\| = 9.81\,\mathrm{m/s^2}$ via secular-equation spherical QCQP rather than tangent-space linearization.
   - Regularizes joint accelerometer bias $b_a$ with a physical Gaussian MAP prior ($\sigma_{b_a} = 0.20\,\mathrm{m/s^2}$) to prevent gauge-nullspace divergence on planar or low-excitation segments.
3. **Improvement 3 — Bidirectional Anisotropic Covariance + MAD-Adaptive Cauchy IRLS + Conditional Fast-Handoff (`isObservabilitySatisfied`)**
   - Propagates bidirectional ESIKF pose covariance paired with IMU preintegration noise into temporal velocity-factor weights.
   - Uses Median Absolute Deviation ($\chi^2_6$ empirical-Bayes variance scaling) inside Cauchy IRLS to automatically adapt outlier downweighting across diverse LiDAR densities and environments (featureless corridors, sparse 16-beam UAV scans, dense 128-beam sweeps).
   - Applies an **Occam's-Razor Conditional Fast-Handoff Gate**: monitors conditional gravity uncertainty $\sigma_{g|b_a}$ (`<= 1.25°`) and velocity uncertainty $\sigma_{v_0}$ (`<= 0.25 m/s`) at 0.5 s checkpoints ($N \in \{10, 15, 20\}$) rather than stalling odometry waiting for unexcited horizontal $b_a$ to decouple, while exporting exact marginal posterior covariances $(P_{g}, P_{v_0}, P_{b_a})$ (`cov_g_tangent`, `cov_v0`, `cov_ba`) for downstream FAST-LIO2 online $b_a$ refinement.

### Ablation Modes
| Mode | Description |
| :--- | :--- |
| `v1_baseline` | D-LI-Init V1 algebraic gravity & velocity formulation (`solveBaselineV1`) with constant-velocity deskewing |
| `v2_imp1` | V1 solver + **Improvement 1** (2nd-order IMU deskewing + Scan-0 self-undistortion) |
| `v2_imp12` | **Imp. 1** + **Imp. 2** (Schur-complement QCQP gravity + Gaussian MAP $b_a$, isotropic physical covariance) |
| `v2_full` | **Imp. 1 + 2 + 3** (Full bidirectional anisotropic covariance + MAD-adaptive Cauchy IRLS + observability monitoring) |
| `v2_unreg_ba` | Diagnostic variant of V2 without Gaussian MAP prior on $b_a$ (`enable_ba_prior = false`, Protocol C only) |

---

## 2. Multi-Dataset Experimental Setup

Executed on Ubuntu 24.04.1 LTS (x86\_64) using [tools/export_dataset.py](../tools/export_dataset.py) and `eval_dynamic_init`. All trajectories underwent pre-export ground-truth gravity alignment (`< 1°–2°`) and scan timestamp (`t_beg` vs `t_end` / pre-deskewed point timing) validation.

| Dataset | Platform | LiDAR | IMU | Clips (`n=64`) | Notes & GT Validation |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Odin1** | Handheld | Livox Mid-360 (non-rep) | Built-in IMU | 26 | 9 sequences (`Outdoor01/02`, `Lobby01/02`, `Corridor01/2`, `Elevator01/02`, `Indoor01`). Excluded `Corridor2_50s/85s` after confirming `/odin1/odometry` diverged (`17.7–49.7 m/s`) past `t=40s`. |
| **NTU-VIRAL** | UAV (`eee_03`, `sbs_01`) | Ouster OS1-16 | VectorNav VN-100 | 14 | 8 mid-flight `eee_03` + 6 mid-flight `sbs_01` clips; linear restamped `t_end`, VN-100 static norm normalization, Leica pos + gyro attitude (`<1.1°` drift). |
| **FAST-LIVO** | Handheld (`hku1`) | Livox Avia (non-rep) | Avia IMU | 6 | `timebase == header.stamp`, `g`-unit IMU scaled to `9.81`, gyro attitude GT (`1.09°` drift over 127s); `v0` GT N/A (`—`). |
| **Boreas-RT** | Autonomous Vehicle (~10 m/s) | Velodyne Alpha-Prime 128 | DMU41 IMU | 4 | Planar ~10 m/s driving (`05ds, 25ds, 5s, 72ds`); Kabsch SVD `R_{dmu,lidar}` (`0.085°/s` RMSE, `0.097°` ENU gravity alignment), pre-deskewed point cloud (`tau = scan_dt`). |
| **NewerCollege21** | Agile Handheld (`1-math-hard`) | Ouster OS0-128 | Alphasense BMI085 | 6 | `2, 10, 18, 26, 34, 42s`; verified `t_beg = header.stamp` (`ht-bt = -0.120s`), genuine BMI085 accel bias (`~[-0.07,-0.04,+0.28] m/s²`), 6-DoF ICP GT. |
| **HILTI 2022** | Construction Handheld (`exp14_basement_2`) | Hesai PandarXT-32 | Alphasense BMI085 | 8 | `6, 12, 15, 18, 32, 35, 50, 60s`; verified float64 epoch `timestamp`, `(qx,qy,qz,qw)` GT (`0.10°` world gravity alignment), zero-gap dynamic segments only (avoiding `0.6s` GT dropouts and stationary stops). |

### Protocols (`--passes 1`)
- **Protocol A (`--max_frames 20`)**: Standard 2.0 s window (4-mode ablation).
- **Protocol B (`--max_frames 10`)**: Rapid 1.0 s short-horizon initialization (4-mode ablation).
- **Protocol C (`--max_frames 20 --ba 0.25,-0.20,0.15 --with_unreg`)**: Synthetic accelerometer bias stress test ($\|b_a\| = 0.354\,\mathrm{m/s^2}$), including unregularized `v2_unreg_ba`.
- **Protocol D (`--adaptive --max_frames 20`)**: Occam-simplified 3-stage Fast-Handoff `v2_full` evaluated at $N \in \{10, 15, 20\}$ (`target_grav_cond_deg = 1.25°`, `target_vel_sigma = 0.25 m/s`).
- **Horizon Sensitivity Sweep (`N in {6, 8, 10, 15, 20}`, `--v1_v2_only`)**: Empirical lower-bound study comparing `v1_baseline` vs `v2_full` across all 64 clips (1,536 total runs across Protocols A–D + Horizon Sweep).

---

## 3. Quantitative Benchmark Results

### Protocol A: Standard 2.0 s Window ($N = 20$)

| Dataset (`n`) | Mode | `g_mean` (°) | `g_med` (°) | `g_p90` (°) | `g_max` (°) | `<2°` (%) | `v0_err` (m/s) | `spd_err` (m/s) | `ba_err` (m/s²) | Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Odin1** (26) | `v1_baseline` | 1.417 | 0.900 | 2.433 | 7.784 | 88.5% | 0.192 | 0.133 | 0.000 | 104.7 |
| | `v2_imp1` | 0.874 | 0.519 | 1.518 | 6.629 | 92.3% | 0.156 | 0.088 | 0.000 | 101.1 |
| | `v2_imp12` | 0.938 | **0.508** | 1.540 | 5.846 | 92.3% | 0.158 | 0.085 | 0.045 | 100.7 |
| | **`v2_full`** | **0.681** | 0.519 | **1.183** | **3.313** | 92.3% | **0.124** | **0.057** | 0.019 | 102.4 |
| **NTU-VIRAL** (14) | `v1_baseline` | 1.061 | 0.824 | 1.410 | 4.536 | 92.9% | 0.108 | 0.108 | 0.000 | 222.3 |
| | `v2_imp1` | **0.853** | **0.736** | **1.190** | 2.423 | 92.9% | **0.061** | **0.061** | 0.000 | 216.5 |
| | `v2_imp12` | 0.875 | 0.769 | 1.252 | **2.395** | 92.9% | 0.061 | 0.061 | 0.063 | 215.1 |
| | `v2_full` | 0.867 | 0.754 | 1.246 | 2.473 | 92.9% | 0.071 | 0.071 | 0.069 | 218.3 |
| **FAST-LIVO** (6) | `v1_baseline` | 1.570 | 1.457 | 2.849 | 3.542 | 66.7% | — | — | 0.000 | 197.5 |
| | `v2_imp1` | 0.843 | 0.661 | 1.449 | 2.069 | 83.3% | — | — | 0.000 | 187.3 |
| | `v2_imp12` | 0.826 | 0.686 | 1.437 | 2.172 | 83.3% | — | — | 0.035 | 186.7 |
| | **`v2_full`** | **0.778** | **0.577** | **1.357** | **1.903** | **100.0%** | — | — | 0.043 | 187.0 |
| **Boreas-RT** (4) | `v1_baseline` | 1.005 | 1.117 | 1.524 | 1.529 | 100.0% | **0.294** | **0.277** | 0.000 | 418.5 |
| | `v2_imp1` | 1.005 | 1.117 | 1.524 | 1.529 | 100.0% | 0.294 | 0.277 | 0.000 | 405.6 |
| | `v2_imp12` | 1.014 | 1.068 | 1.591 | 1.667 | 100.0% | 0.298 | 0.279 | 0.024 | 404.8 |
| | **`v2_full`** | **0.919** | **0.990** | **1.393** | **1.446** | 100.0% | 0.302 | 0.290 | 0.025 | 402.1 |
| **NewerCollege21** (6) | `v1_baseline` | 1.696 | 1.893 | 2.636 | 3.096 | 66.7% | 0.315 | 0.223 | 0.000 | 482.0 |
| | `v2_imp1` | 0.575 | 0.591 | **0.944** | 1.008 | 100.0% | 0.185 | 0.044 | 0.000 | 457.5 |
| | `v2_imp12` | 0.576 | 0.530 | 1.008 | 1.016 | 100.0% | **0.087** | **0.036** | 0.211 | 454.9 |
| | **`v2_full`** | **0.566** | **0.523** | 0.988 | **0.989** | **100.0%** | 0.089 | 0.037 | 0.228 | 447.0 |
| **HILTI22** (8) | `v1_baseline` | 1.386 | 1.241 | 2.278 | **2.404** | 75.0% | 0.182 | 0.107 | 0.000 | 102.6 |
| | `v2_imp1` | 1.097 | 0.778 | **1.734** | 3.049 | 87.5% | 0.122 | **0.031** | 0.000 | 97.9 |
| | `v2_imp12` | 1.144 | 0.777 | 1.979 | 3.267 | 87.5% | 0.085 | 0.047 | 0.157 | 97.1 |
| | **`v2_full`** | **1.065** | **0.710** | 1.808 | 2.889 | **87.5%** | **0.082** | 0.035 | 0.112 | 99.9 |
| **Overall** (64) | `v1_baseline` | 1.350 | 0.993 | 2.350 | 7.784 | 84.4% | 0.190 | 0.143 | 0.000 | 193.8 |
| | `v2_imp1` | 0.875 | 0.630 | 1.524 | 6.629 | 92.2% | 0.141 | 0.082 | 0.000 | 186.5 |
| | `v2_imp12` | 0.910 | 0.644 | 1.595 | 5.846 | 92.2% | 0.127 | 0.082 | 0.076 | 185.6 |
| | **`v2_full`** | **0.783** | **0.612** | **1.331** | **3.313** | **93.8%** | **0.114** | **0.071** | 0.064 | 186.4 |

### Protocol B: Rapid 1.0 s Window ($N = 10$)

| Dataset (`n`) | Mode | `g_mean` (°) | `g_med` (°) | `g_p90` (°) | `g_max` (°) | `<2°` (%) | `v0_err` (m/s) | `spd_err` (m/s) | `ba_err` (m/s²) | Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Odin1** (26) | `v1_baseline` | 2.364 | 2.096 | 3.279 | 10.681 | 42.3% | 0.280 | 0.223 | 0.000 | 48.8 |
| | **`v2_imp1`** | **1.125** | **0.842** | 1.267 | 9.976 | **96.2%** | 0.179 | 0.092 | 0.000 | 47.4 |
| | `v2_imp12` | 1.126 | 0.853 | 1.269 | 9.491 | 96.2% | 0.180 | 0.091 | 0.031 | 46.1 |
| | `v2_full` | 1.208 | 0.967 | **1.262** | **9.059** | **96.2%** | **0.164** | **0.077** | 0.015 | 46.3 |
| **NTU-VIRAL** (14) | `v1_baseline` | 3.964 | 3.287 | 6.480 | 9.168 | 14.3% | 0.251 | 0.251 | 0.000 | 97.4 |
| | **`v2_imp1`** | **1.765** | **1.326** | **3.304** | **4.377** | **64.3%** | **0.106** | **0.106** | 0.000 | 97.4 |
| | `v2_imp12` | 1.819 | 1.406 | 3.434 | 4.525 | 64.3% | 0.108 | 0.108 | 0.128 | 95.7 |
| | `v2_full` | 1.953 | 1.625 | 3.740 | 4.808 | 57.1% | 0.131 | 0.131 | 0.075 | 94.4 |
| **FAST-LIVO** (6) | `v1_baseline` | 6.027 | 4.720 | 11.005 | 15.277 | 0.0% | — | — | 0.000 | 100.0 |
| | `v2_imp1` | 0.980 | 0.711 | 1.974 | 2.750 | 83.3% | — | — | 0.000 | 94.7 |
| | **`v2_imp12`** | **0.928** | **0.601** | **1.822** | **2.634** | **83.3%** | — | — | 0.025 | 92.2 |
| | `v2_full` | 1.103 | 0.767 | 2.175 | 3.373 | 83.3% | — | — | 0.029 | 94.1 |
| **Boreas-RT** (4) | `v1_baseline` | 0.951 | 0.951 | 1.208 | 1.260 | 100.0% | 0.271 | 0.263 | 0.000 | 187.1 |
| | **`v2_full`** | **0.939** | 0.959 | 1.229 | 1.263 | 100.0% | 0.273 | 0.265 | 0.098 | 184.3 |
| **NewerCollege21** (6) | `v1_baseline` | 5.398 | 5.245 | 8.967 | 8.979 | 16.7% | 0.509 | 0.457 | 0.000 | 223.4 |
| | `v2_imp1` | 0.558 | 0.570 | 0.820 | **0.888** | 100.0% | 0.147 | 0.065 | 0.000 | 208.3 |
| | **`v2_imp12`** | **0.548** | 0.572 | **0.819** | 0.927 | 100.0% | 0.130 | 0.064 | 0.094 | 206.7 |
| | `v2_full` | 0.587 | **0.530** | 0.971 | 1.027 | **100.0%** | **0.129** | **0.057** | 0.129 | 199.6 |
| **HILTI22** (8) | `v1_baseline` | 2.585 | 2.693 | 3.776 | 5.090 | 37.5% | 0.254 | 0.190 | 0.000 | 47.1 |
| | `v2_imp1` | 1.220 | **0.704** | 2.167 | 4.320 | 87.5% | 0.082 | 0.046 | 0.000 | 46.1 |
| | **`v2_imp12`** | **1.130** | 0.734 | **1.865** | **3.384** | **87.5%** | **0.075** | **0.042** | 0.067 | 45.9 |
| | `v2_full` | 1.174 | 0.852 | 1.920 | 3.504 | 87.5% | 0.083 | 0.050 | 0.036 | 44.6 |
| **Overall** (64) | `v1_baseline` | 3.281 | 2.526 | 6.480 | 15.277 | 32.8% | 0.293 | 0.252 | 0.000 | 89.0 |
| | `v2_imp1` | 1.199 | **0.842** | **2.536** | 9.976 | **87.5%** | 0.151 | 0.098 | 0.000 | 86.5 |
| | **`v2_imp12`** | **1.195** | 0.853 | 2.544 | 9.491 | **87.5%** | **0.149** | 0.098 | 0.065 | 84.8 |
| | `v2_full` | 1.282 | 0.980 | 2.650 | **9.059** | 85.9% | **0.149** | **0.097** | 0.048 | 84.1 |

### Protocol C: Synthetic Bias Stress Test ($N = 20$, $b_a = [0.25, -0.20, 0.15]^\top\,\mathrm{m/s^2}$)

| Dataset (`n`) | Mode | `g_mean` (°) | `g_med` (°) | `g_max` (°) | `<2°` (%) | `v0_err` (m/s) | `spd_err` (m/s) | `ba_err` (m/s²) | Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** (64) | `v1_baseline` | 2.367 | 2.070 | 6.975 | 43.8% | 0.228 | 0.156 | 0.354 | 190.4 |
| | `v2_imp1` | 2.060 | 1.881 | 5.934 | 60.9% | 0.181 | 0.090 | 0.354 | 186.2 |
| | `v2_imp12` | 1.998 | 1.895 | 6.464 | **62.5%** | 0.128 | 0.079 | 0.326 | 184.2 |
| | **`v2_full`** | **1.898** | **1.709** | **5.280** | 60.9% | **0.115** | **0.069** | **0.324** | 187.0 |
| | `v2_unreg_ba` | 26.551 | 8.683 | 172.885 | 14.1% | 0.149 | 0.099 | 3.870 | 187.1 |

Per-dataset breakdown in Protocol C highlights extreme sensitivity of unregularized bias estimation (`v2_unreg_ba`): `NTU-VIRAL` (`84.490°`, `max 172.885°`), `Boreas-RT` (`16.965°`, planar drive), `HILTI22` (`12.089°`), `Odin1` (`10.843°`), `FAST-LIVO` (`7.141°`), `NewerCollege21` (`4.510°`). Gaussian MAP prior eliminates this gauge-mode divergence across all 64 clips.

### Protocol D: Occam-Simplified Adaptive Fast-Handoff (`v2_full`, $N \in \{10, 15, 20\}$)

| Dataset | `n` | `g_mean` (°) | `g_med` (°) | `g_p90` (°) | `g_max` (°) | `<2°` (%) | `v0_err` (m/s) | `spd_err` (m/s) | `ba_err` (m/s²) | `N` (min–max) | Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Odin1 (Mid360)** | 26 | 0.690 | 0.525 | 1.066 | 3.313 | 92.3% | 0.123 | 0.055 | 0.019 | 16.7 (15–20) | 116.6 |
| **NTU-VIRAL (OS1-16)** | 14 | 0.981 | 0.885 | 1.558 | 1.883 | **100.0%** | 0.090 | 0.090 | 0.077 | 15.7 (15–20) | 240.4 |
| **FAST-LIVO (Avia)** | 6 | 0.785 | 0.650 | 1.383 | 1.954 | **100.0%** | — | — | 0.039 | 15.8 (15–20) | 282.8 |
| **Boreas-RT (VLP-128)** | 4 | 0.939 | 0.959 | 1.229 | 1.263 | **100.0%** | 0.273 | 0.265 | 0.098 | **10.0** (10–10) | 202.5 |
| **NewerCollege21 (OS0-128)** | 6 | 0.587 | 0.530 | 0.971 | 1.027 | **100.0%** | 0.129 | 0.057 | 0.129 | **10.0** (10–10) | 244.5 |
| **HILTI22 (XT-32)** | 8 | 1.008 | 0.669 | 1.703 | 2.889 | 87.5% | 0.082 | 0.036 | 0.085 | 15.6 (15–20) | 98.6 |
| **Overall** | **64** | **0.808** | **0.645** | **1.463** | **3.313** | **95.3%** | 0.121 | 0.076 | 0.057 | **15.2** (10–20) | 174.4 |

### Horizon Sensitivity Sweep (Overall `n = 64`, Fixed $N \in \{6, 8, 10, 15, 20\}$)

| `N` (~Duration) | Mode | `g_mean` (°) | `g_med` (°) | `g_p90` (°) | `g_max` (°) | `<2°` (%) | `v0_err` (m/s) | `spd_err` (m/s) | Time (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `6` (~0.5 s) | `v1_baseline` | 10.111 | 8.797 | 18.254 | 37.453 | 10.9% | 0.479 | 0.431 | 59.8 |
| `6` (~0.5 s) | **`v2_full`** | **2.786** | **1.859** | **5.061** | **12.236** | **53.1%** | **0.228** | **0.143** | 51.3 |
| `8` (~0.7 s) | `v1_baseline` | 5.745 | 4.602 | 10.749 | 26.509 | 17.2% | 0.380 | 0.332 | 82.4 |
| `8` (~0.7 s) | **`v2_full`** | **1.912** | **1.335** | **3.499** | **7.789** | **64.1%** | **0.193** | **0.128** | 72.7 |
| `10` (~0.9 s) | `v1_baseline` | 3.281 | 2.526 | 6.480 | 15.277 | 32.8% | 0.293 | 0.252 | 105.8 |
| `10` (~0.9 s) | **`v2_full`** | **1.282** | **0.980** | **2.650** | **9.059** | **85.9%** | **0.149** | **0.097** | 90.9 |
| `15` (~1.4 s) | `v1_baseline` | 1.608 | 1.172 | 3.371 | 10.616 | 75.0% | 0.212 | 0.169 | 165.4 |
| `15` (~1.4 s) | **`v2_full`** | **0.846** | **0.638** | **1.496** | **6.798** | **96.9%** | **0.128** | **0.082** | 144.9 |
| `20` (~1.9 s) | `v1_baseline` | 1.350 | 0.993 | 2.350 | 7.784 | 84.4% | 0.190 | 0.143 | 226.7 |
| `20` (~1.9 s) | **`v2_full`** | **0.783** | **0.612** | **1.331** | **3.313** | **93.8%** | **0.114** | **0.071** | 210.1 |

### Outer-Refinement Convergence Ablation (`v2_full`, `n = 64`, `Passes = 0, 1, 2, 3`)

| Window | `Passes` | `g_mean` (°) | `g_med` (°) | `g_p90` (°) | `g_max` (°) | `<2°` (%) | `v0_err` (m/s) | `spd_err` (m/s) | `ba_err` (m/s²) | Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`N=10` (~1.0 s)** | `0` (Pass 0 only) | 7.802 | 6.066 | 15.085 | 37.270 | 10.9% | 0.468 | 0.244 | 0.023 | 65.1 |
| | **`1` (Default)** | **1.282** | 0.980 | 2.790 | **9.059** | **85.9%** | **0.149** | **0.097** | 0.048 | **97.4** |
| | `2` | 1.338 | **0.878** | 2.566 | 12.453 | 84.4% | 0.154 | 0.105 | 0.048 | 110.8 |
| | `3` | 1.346 | 0.879 | **2.494** | 14.661 | 84.4% | 0.157 | 0.109 | 0.049 | 145.5 |
| **`N=20` (~2.0 s)** | `0` (Pass 0 only) | 2.778 | 1.978 | 5.840 | 15.845 | 51.6% | 0.326 | 0.164 | 0.045 | 148.2 |
| | **`1` (Default)** | **0.783** | 0.612 | 1.344 | **3.313** | 93.8% | 0.114 | 0.071 | 0.064 | **214.0** |
| | `2` | 0.791 | **0.604** | 1.296 | 4.003 | **95.3%** | **0.111** | **0.067** | 0.062 | 276.3 |
| | `3` | 0.792 | 0.610 | **1.264** | 4.290 | **95.3%** | 0.112 | 0.068 | 0.062 | 309.4 |

A single outer refinement pass (`Passes = 1`: Pass-0 LGO -> Scan-0 self-undistortion + 2nd-order ballistic deskewing Pass 1) achieves an 83.6% (`N=10`) and 71.8% (`N=20`) error drop while keeping worst-case `g_max` bounded; extra passes (`2–3`) increase runtime by 30%–50% with negligible median change and slight worst-case drift on degenerate segments.

---

## 4. Key Takeaways

1. **Improvement 1 breaks the 1.0 s horizon wall (Horizon Sweep & Protocol B)**: Although 3 scans is the algebraic lower bound, 10 Hz Pass-0 $1/T^2$ noise limits practical accuracy at `N=6–8` (`2.79°–1.91°` mean for V2 vs `10.11°–5.75°` for V1). By `N=10` (1.0 s), 2nd-order deskewing cuts error by **61%** (`3.281° -> 1.282°`, `<2°` jumping `32.8% -> 85.9%`), and by `N=15` (1.5 s) reaches **`0.846°` mean (`96.9% <2°`)**.
2. **Real-world bias & outlier robustness (`NewerCollege21` & `Odin1`)**: NewerCollege21's Alphasense BMI085 exhibits a genuine uncalibrated bias around `~0.28–0.30 m/s²`. Joint MAP $b_a$ estimation + 2nd-order deskewing cuts gravity error **3×** (`1.696° -> 0.566°`, `100% <2°`) and `v0_err` **3.5×** (`0.315 -> 0.089 m/s`). On Odin1, MAD-adaptive Cauchy IRLS + anisotropic covariance cuts worst-case `g_max` from `7.784°` (V1) and `6.629°` (unweighted Imp.1) down to `3.313°`.
3. **MAP $b_a$ prior + covariance handoff cleanly separates initialization from downstream SLAM**: Protocol C proves leaving $b_a$ unregularized (`v2_unreg_ba`) causes catastrophic collapse (`26.551°` mean, `172.9°` max) due to $g$–$b_a$ gauge collinearity on planar/low-excitation segments (`Boreas-RT` `16.97°`, `NTU-VIRAL` `84.49°`). With MAP regularization, observable vertical $b_{a,\parallel}$ is absorbed immediately to clean up $v_0$, while unexcited horizontal $b_{a,\perp}$ stays bounded at 0 with large posterior variance `cov_ba` ready for downstream FAST-LIO2 refinement.
4. **Occam-simplified Fast-Handoff (`N = 15.2` mean, `95.3% <2°`, `174.4 ms`)**: Gating only on conditional $\sigma_{g|b_a} \le 1.25^\circ$ and $\sigma_{v_0} \le 0.25\,\mathrm{m/s}$ hands off dense 128-beam platforms (`Boreas-RT`, `NewerCollege21`) at **`N = 10` (1.0 s)** with `100% <2°`, while automatically extending sparse UAV (`NTU-VIRAL`: `15.7` frames, `100% <2°`) and degenerate corridors (`Odin1`: `16.7` frames) only when needed — cutting average initialization latency by **24%** vs fixed `N=20` while raising `<2°` reliability to **95.3%**.

---

## 5. Live ROS 1 Closed-Loop Full-Sequence Evaluation

To verify downstream closed-loop SLAM accuracy inside the full ROS 1 FAST-LIO2 ESIKF pipeline (`d-li-init:noetic`), we evaluate dynamic mid-motion segments across three distinct sensor suites (`NewerCollege21` Ouster OS0-128 + BMI085 with `R_IL = diag(1,-1,-1)`, `HILTI 2022` Hesai PandarXT-32 + Alphasense with `R_IL = [[0,-1,0],[-1,0,0],[0,0,-1]]`, and `NTU-VIRAL` Ouster OS1-16 + VN-100 UAV flight).

### ROS 1 V2 Parameters & Runtime Architecture
- `/Use_V2_Init` (`bool`, default `true`): Enables 3-stage V2 initialization inside [src/IMU_Processing.hpp](../src/IMU_Processing.hpp) and [src/laserMapping.cpp](../src/laserMapping.cpp), running Pass 0 cleanly in IMU world frame `I_0` (`use_lio_esikf`) with `KD_TREE::Reset()` ([include/ikd-Tree/ikd_Tree.cpp](../include/ikd-Tree/ikd_Tree.cpp)) for thread-safe Pass-0 to Pass-1 map reset, Scan-0 dynamic self-undistortion, and eigenvalue-clamped SPD posterior covariance handoff.
- `/V2_Adaptive_Handoff` (`bool`, default `true`): Enables 3-stage Fast-Handoff checkpoints at $N \in \{10, 15, 20\}$.
- `/Save_TUM_Path` (`string`, default `""`): Exports post-handoff trajectory poses in TUM format (`t x y z qx qy qz qw`) for evaluation via [tools/eval_trajectory_ape.py](../tools/eval_trajectory_ape.py) (`SE(3)` Umeyama rigid alignment).
- For `NTU-VIRAL eee_03`, `/os1_cloud_node1/points` stamps `header.stamp` at scan end rather than scan start (`oust_handler` convention); headers were shifted by `-max(pt.t)` so scan bounds match IMU measurements cleanly across all three compared modes (`--lever_arm -0.293656 -0.012288 -0.273095` applied for Leica prism offset).

### Full-Sequence Closed-Loop Position APE (`m`)

| Sequence (Start) | Mode | Handoff `N` | Matched (`dur` / `len_gt`) | APE RMSE (m) | Median (m) | Max (m) | Status / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NewerCollege21 `1-math-hard`** | `FAST-LIO2 Static` | 10 (static) | 480 (47.9 s / 66.3 m) | 0.395 | 0.179 | 2.691 | Large initial transient (`Acc norm=8.83`) |
| (`t0+2s`, ~18° tilt, 1.7 m/s) | `D-LI-Init V1` | Diverged | 19 (1.8 s / 2.4 m) | 1.332 | 1.293 | 2.100 | **Diverged + segfault** (`!imu_en` / non-id `R_IL`) |
| | **`D-LI-Init V2 (Ours)`** | **15** (1.5 s) | 473 (47.2 s / 65.1 m) | **0.040** | **0.038** | **0.090** | `sig_gc=0.84°`, `sig_v=0.120 m/s` |
| **HILTI 2022 `exp14_basement_2`** | `FAST-LIO2 Static` | 10 (static) | 626 (67.5 s / 37.3 m) | 2680.157 | 2343.411 | 6136.610 | **Diverged** (`Acc norm=11.30`, `len=9753.8 m`) |
| (`t0+6s`, 1.16 m/s, `R_IL != I`) | `D-LI-Init V1` | Diverged | 606 (65.5 s / 35.5 m) | 6150.136 | 5541.015 | 12826.649 | **Diverged** (`len=19991.0 m`, `!imu_en` bug) |
| | **`D-LI-Init V2 (Ours)`** | **15** (1.5 s) | 612 (66.1 s / 36.1 m) | **0.094** | **0.063** | **0.367** | `sig_gc=1.15°`, `sig_v=0.159 m/s` |
| **NTU-VIRAL `eee_03`** | `FAST-LIO2 Static` | 10 (static) | 797 (79.6 s / 68.8 m) | 0.850 | 0.656 | 2.589 | Mis-scaled gravity (`Acc norm=9.16`) |
| (`t0+35s..115s`, 1.45 m/s UAV) | `D-LI-Init V1` | Diverged | 666 (66.5 s / 57.0 m) | 53.522 | 37.130 | 129.507 | **Diverged** (`len=793.7 m`, exited early) |
| | **`D-LI-Init V2 (Ours)`** | **15** (1.5 s) | 785 (78.4 s / 67.5 m) | **0.134** | **0.116** | **0.268** | `sig_gc=1.07°`, `sig_v=0.167 m/s` |

Across all three mid-motion sequences, **D-LI-Init V2 (Ours)** consistently hands off in **`1.5 s` (`N = 15`)** and achieves **4.0 cm – 13.4 cm** closed-loop RMSE, whereas **D-LI-Init V1** diverges on all three (non-identity `R_IL` Pass-0 frame mismatch on NC21/HILTI22 and noisy sparse UAV motion on NTU-VIRAL) and **FAST-LIO2 Static** either diverges completely (`HILTI22: 2680 m`) or suffers **6.3×–9.9× higher APE RMSE** (`0.850 m` on `NTU-VIRAL`, `0.395 m` on `NC21`).
