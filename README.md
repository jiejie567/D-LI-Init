<div align="center">
  <h1>D-LI-Init</h1>
  <h2>Dynamic Initialization for LiDAR-Inertial SLAM</h2>
  <p><strong>This work has been accepted to <i>IEEE/ASME Transactions on Mechatronics (T-MECH 2025)</i>.</strong></p>
  <br>

  [![Code](https://img.shields.io/badge/Code-GitHub-blue?logo=github)](https://github.com/jiejie567/D-LI-Init)
  [![arXiv](https://img.shields.io/badge/arXiv-2504.01451-b31b1b.svg)](https://arxiv.org/abs/2504.01451)
  [![Video](https://img.shields.io/badge/%E5%B0%8F%E7%BA%A2%E4%B9%A6-video-ED1C24.svg)](http://xhslink.com/a/K2wFdXult2M9)
  [![License](https://img.shields.io/badge/License-GPLv2-green.svg)](LICENSE)

</div>

<p align="center">
  <img src="image/motivations.png" width="80%">
  <br><em>Demonstration of real-world scenarios where the robot requires dynamic initialization, along with point cloud maps created using SOTA algorithms and ours.</em>
</p>
<p align="center">
  <img src="image/Overview.png" width="80%">
  <br><em>System Overview: Robust Dynamic Initialization Pipeline</em>
</p>

## Abstract

The accuracy of the initial state, including initial velocity, gravity direction, and IMU biases, is critical for the initialization of LiDAR-inertial SLAM systems. Inaccurate initial values can reduce initialization speed or lead to failure. When the system faces urgent tasks, robust and fast initialization is required while the robot is moving, such as during the swift assessment of rescue environments after natural disasters, bomb disposal, and restarting LiDAR-inertial SLAM in rescue missions. However, existing initialization methods usually require the platform to remain stationary, which is ineffective when the robot is in motion.

To address this issue, this paper introduces a robust and fast dynamic initialization method for LiDAR-inertial systems (**D-LI-Init**). This method iteratively aligns LiDAR-based odometry with IMU measurements to achieve system initialization. To enhance the reliability of the LiDAR odometry module, the LiDAR and gyroscope are tightly integrated within the ESIKF framework. The gyroscope compensates for rotational distortion in the point cloud, while translational distortion compensation occurs during the iterative update phase, resulting in the output of LiDAR-gyroscope odometry. The proposed method can initialize the system whether the robot is moving or stationary, regardless of specific motion patterns, and has been validated across ground vehicles, handheld devices, and UAVs.

**Contributors**: [Jie Xu](https://github.com/jiejie567), [Yongxin Ma](https://github.com/lian-yue0515), Yixuan Li, Xuanxuan Zhang, Jun Zhou, Shenghai Yuan, Lihua Xie

### News
* **[23/03/2025]**: D-LI-Init is accepted to *IEEE/ASME Transactions on Mechatronics (T-MECH 2025)*.

---

## 1. Prerequisites

### 1.1 Ubuntu and ROS
* Ubuntu 18.04 / 20.04
* [ROS](http://wiki.ros.org/ROS/Installation) Melodic / Noetic (`pcl_ros`, `eigen_conversions`, `tf`, `rviz`)

### 1.2 System Libraries
* [PCL](http://www.pointclouds.org/downloads/linux.html) >= 1.8
* [Eigen](http://eigen.tuxfamily.org/index.php?title=Main_Page) >= 3.3.4
* `libfmt-dev` (required by bundled Sophus; e.g., `sudo apt install libfmt-dev`)

### 1.3 livox_ros_driver
Follow [livox_ros_driver Installation](https://github.com/Livox-SDK/livox_ros_driver).

---

## 2. Build

Clone the repository into your catkin workspace and build:
```bash
cd ~/catkin_ws/src
git clone https://github.com/jiejie567/D-LI-Init.git
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

### Build with Docker (ROS Noetic)
```bash
git clone https://github.com/jiejie567/D-LI-Init.git
cd D-LI-Init
docker build -t d-li-init:noetic .
docker run -it --rm --net=host d-li-init:noetic
```

---

## 3. Run

```bash
# Terminal 1: run D-LI-Init
cd ~/catkin_ws
source devel/setup.bash
roslaunch lidar_imu_init <sensor>.launch

# Terminal 2: play rosbag
rosbag play xxx.bag
```

### Supported LiDARs

| LiDAR | Launch File | Config File |
| :--- | :--- | :--- |
| Livox Avia | `launch/livox_avia.launch` | `config/avia.yaml` |
| Livox Horizon | `launch/livox_horizon.launch` | `config/horizon.yaml` |
| Livox Mid-360 | `launch/livox_mid360.launch` | `config/mid360.yaml` |
| Velodyne | `launch/velodyne.launch` | `config/velodyne.yaml` |
| Ouster | `launch/ouster.launch` | `config/ouster.yaml` |
| Hesai PandarXT | `launch/hesai_pandarXT.launch` | `config/pandar.yaml` |
| RoboSense | `launch/robosense.launch` | `config/robosense.yaml` |

### Key Launch Parameters

| Parameter | Description |
| :--- | :--- |
| `Data_accum_length` | Number of LiDAR scans accumulated for dynamic initialization (default: `20`). |
| `Iteration_NUM` | Maximum outer refinement iterations between LGO/LIO and linear alignment. |
| `Iteration` | Convergence threshold on estimated gravity norm change across iterations. |
| `LGO_MODE` | Run LiDAR-Gyroscope Odometry only without dynamic initialization (`0` = disabled). |
| `LO_MODE` | Run pure LiDAR odometry without IMU when `LGO_MODE` is enabled (`0` = disabled). |
| `LIO_MODE` | Bypass dynamic initialization and run static-init LIO directly (`0` = disabled). |

### Plotting Results & Standalone Math Tests

Visualize logged velocity, gyroscope bias, and gravity convergence from `Log/Li_D_init_fastlio.txt`:
```bash
python3 python_code/result_plot.py --input Log/Li_D_init_fastlio.txt
# Or save directly in headless environments:
python3 python_code/result_plot.py --input Log/Li_D_init_fastlio.txt --save Log/state_convergence.png
```

Run the standalone C++14/Eigen mathematical unit tests (verifies `TangentBasis`, pre-integration Jacobian slices, IMU interpolation weights, and synthetic 20-frame dynamic alignment):
```bash
g++ -std=c++14 -O2 -I/usr/include/eigen3 tests/test_dynamic_init_math.cpp -o /tmp/test_dynamic_init_math
/tmp/test_dynamic_init_math
```

---

## 4. Changelog & Maintenance Fixes

Compared to the initial research prototype, this release includes:
* **Algorithm & Numerical Fixes**:
  * Fixed `RefineGravity` / `RefineGravity_withoutba` normal-equation matrices (`A`, `b`) not being zeroed inside the tangent-space refinement loop.
  * Fixed frame-end IMU linear interpolation weights in `Forward_propagation_with_imu` and enabled full accumulated position propagation (`pos_imu`) with consistent Jacobian blocks.
  * Fixed the `dv_dbg` Jacobian block index in `IntegrationBase::evaluate` and made `TangentBasis` colinearity checks numerically robust.
  * Strengthened outer refinement convergence checks across gravity norm, gravity vector, and initial velocity `V_0`, and added defensive finite/frame-count guards in `Dynamic_init`.
* **Memory & Stability Fixes**:
  * Replaced raw `IntegrationBase*` pointers with `std::shared_ptr<IntegrationBase>` to eliminate per-frame leaks and undefined destructor behavior.
  * Replaced hardcoded author local paths with `ROOT_DIR`-relative `Log/` paths (`FILE_DIR` / `DEBUG_FILE_DIR`) and added `Log/.gitkeep`.
  * Fixed null-check ordering, `feats_undistort->clear()`, and `standard_pcl_cbk` buffer resets on timestamp loopback.
* **Build, Tools & Configuration Cleanups**:
  * Removed unused `Ceres`, `PythonLibs`, and `matplotlibcpp.h` dependencies from `CMakeLists.txt` and headers; disabled unused Sophus internal test/example targets for faster builds; enabled OpenMP on ARM/aarch64 platforms and defaulted build type to `Release`.
  * Fixed all `launch/*.launch` files (`D_Li_init.rviz` references, stray debug text, and `LIO_MODE=0` in `hesai_pandarXT.launch`) and removed the case-colliding duplicate `rviz_cfg/D_LI_init.rviz`.
  * Updated `python_code/result_plot.py` and `matlab_code/result_plot.m` to plot `Log/Li_D_init_fastlio.txt`, added `tests/test_dynamic_init_math.cpp`, `.gitignore`, `Dockerfile` (verified end-to-end with `ros:noetic` + `catkin_make`), and updated `package.xml`.

---

## Citation

If you use D-LI-Init in any academic work, please cite our paper ([IEEE Xplore](https://ieeexplore.ieee.org/document/10965521)):
```bibtex
@ARTICLE{10965521,
  author={Xu, Jie and Ma, Yongxin and Li, Yixuan and Zhang, Xuanxuan and Zhou, Jun and Yuan, Shenghai and Xie, Lihua},
  journal={IEEE/ASME Transactions on Mechatronics},
  title={Dynamic Initialization for LiDAR-Inertial SLAM},
  year={2025},
  volume={},
  number={},
  pages={1-12},
  keywords={Odometry;Laser radar;Simultaneous localization and mapping;Accuracy;Vehicle dynamics;Gyroscopes;Gravity;Point cloud compression;Distortion;State estimation;Dynamic initialization;LiDAR-gyroscope odometry;LiDAR-inertial;simultaneous location and mapping (SLAM)},
  doi={10.1109/TMECH.2025.3554878}}
```

## Acknowledgements
* Thanks to [FAST_LIO](https://github.com/hku-mars/FAST_LIO).
* Thanks to [I2EKF-LO](https://github.com/YWL0720/I2EKF-LO).
* Thanks to co-author repository [lian-yue0515/D-LI-Init](https://github.com/lian-yue0515/D-LI-Init).

## License
The source code is released under the [GPLv2](LICENSE) license.
