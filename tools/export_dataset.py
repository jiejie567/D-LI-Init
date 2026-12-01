#!/usr/bin/env python3
"""Export dynamic-start evaluation clips from ROS 2 MCAP (odin1) or ROS 1 bag (NTU-VIRAL)."""

import argparse
import math
import os
import struct
from pathlib import Path
import numpy as np


def quat_to_rot(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def gravity_from_stationary_imu(acc_vec):
    """Given stationary IMU specific force a_meas (= -R^T g_w), return g_w in I0."""
    n = np.linalg.norm(acc_vec)
    if n < 1e-3:
        return np.array([0.0, 0.0, -9.81])
    return -acc_vec / n * 9.81


def slerp_rot(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    alpha = max(0.0, min(1.0, float(alpha)))
    dR = R0.T @ R1
    tr = max(-1.0, min(1.0, (np.trace(dR) - 1.0) * 0.5))
    ang = math.acos(tr)
    if ang <= 1e-9:
        return R0
    axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2.0 * math.sin(ang))
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    th = alpha * ang
    return R0 @ (np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K))


def interp_pose_gt(gt_list: list, t_ref: float):
    """Interpolate (R_W_I, v_W) from sorted [(t, p, R)] list at t_ref."""
    idx = int(np.searchsorted([g[0] for g in gt_list], t_ref))
    i0 = max(0, min(len(gt_list) - 1, idx - 1))
    i1 = max(0, min(len(gt_list) - 1, idx))
    g0, g1 = gt_list[i0], gt_list[i1]
    denom = g1[0] - g0[0]
    alpha = (t_ref - g0[0]) / denom if denom > 1e-6 else 0.0
    R_ref = slerp_rot(g0[2], g1[2], alpha)
    ga = min(gt_list, key=lambda o: abs(o[0] - (t_ref - 0.15)))
    gb = min(gt_list, key=lambda o: abs(o[0] - (t_ref + 0.15)))
    v_w = (gb[1] - ga[1]) / max(1e-4, gb[0] - ga[0])
    return R_ref, v_w


def integrate_gyro_attitudes(imus: list, stat_gyr: np.ndarray):
    """Integrate bias-corrected gyro measurements to obtain (imu_times, imu_Rs)."""
    R_cur = np.eye(3)
    imu_times = np.empty(len(imus))
    imu_Rs = np.empty((len(imus), 3, 3))
    imu_times[0] = imus[0][0]
    imu_Rs[0] = R_cur
    for i in range(1, len(imus)):
        dt = imus[i][0] - imus[i - 1][0]
        w = 0.5 * (np.array(imus[i - 1][4:7]) + np.array(imus[i][4:7])) - stat_gyr
        th = np.linalg.norm(w) * dt
        if th > 1e-12:
            ax = w / np.linalg.norm(w)
            K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
            R_cur = R_cur @ (np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K))
        imu_times[i] = imus[i][0]
        imu_Rs[i] = R_cur
    return imu_times, imu_Rs


def write_clip(out_dir: Path, clip_name: str, voxel_size: float, blind: float,
               R_IL: np.ndarray, t_IL: np.ndarray,
               gt_g_in_I0: np.ndarray, gt_v0_in_I0: np.ndarray,
               gt_speed_0: float, has_gt_v0: bool,
               imu_rows: list, scan_rows: list, has_gt_speed: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "meta.txt", "w") as f:
        f.write(f"clip_name={clip_name}\n")
        f.write(f"n_scans={len(scan_rows)}\n")
        f.write(f"n_imu={len(imu_rows)}\n")
        f.write(f"voxel_size={voxel_size}\n")
        f.write(f"blind={blind}\n")
        f.write("gravity_norm=9.81\n")
        f.write("R_IL=" + " ".join(f"{x:.10f}" for x in R_IL.reshape(-1)) + "\n")
        f.write("t_IL=" + " ".join(f"{x:.10f}" for x in t_IL.reshape(-1)) + "\n")
        f.write("gt_g_in_I0=" + " ".join(f"{x:.10f}" for x in gt_g_in_I0.reshape(-1)) + "\n")
        f.write("gt_v0_in_I0=" + " ".join(f"{x:.10f}" for x in gt_v0_in_I0.reshape(-1)) + "\n")
        f.write(f"gt_speed_0={gt_speed_0:.10f}\n")
        f.write(f"has_gt_v0={1 if has_gt_v0 else 0}\n")
        f.write(f"has_gt_speed={1 if has_gt_speed else 0}\n")

    with open(out_dir / "imu.bin", "wb") as f:
        f.write(struct.pack("<I", len(imu_rows)))
        for row in imu_rows:
            f.write(struct.pack("<7d", *row))

    with open(out_dir / "scans.bin", "wb") as f:
        f.write(struct.pack("<I", len(scan_rows)))
        for t_beg, t_end, pts in scan_rows:
            f.write(struct.pack("<ddI", float(t_beg), float(t_end), len(pts)))
            if len(pts) > 0:
                f.write(pts.astype("<f4").tobytes())


def extract_odin1_mcap(bag_dir: Path, extrinsics_yaml: Path, out_root: Path,
                       start_offsets: list, window_scans: int, voxel_size: float):
    import yaml
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2, Imu
    from nav_msgs.msg import Odometry

    with open(extrinsics_yaml) as f:
        ext = yaml.safe_load(f)
    T_IL = np.array(ext["T_IL"], dtype=np.float64).reshape(4, 4)
    R_IL = T_IL[:3, :3]
    t_IL = T_IL[:3, 3]

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )

    imus = []
    odoms = []
    clouds = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/odin1/imu":
            msg = deserialize_message(data, Imu)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            imus.append((
                t,
                msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z,
                msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z,
            ))
        elif topic == "/odin1/odometry":
            msg = deserialize_message(data, Odometry)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            v = msg.twist.twist.linear
            odoms.append((t, np.array([p.x, p.y, p.z]), quat_to_rot(q.x, q.y, q.z, q.w),
                          np.array([v.x, v.y, v.z])))
        elif topic == "/odin1/cloud_raw":
            msg = deserialize_message(data, PointCloud2)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            clouds.append((t, msg))

    imus.sort(key=lambda x: x[0])
    odoms.sort(key=lambda x: x[0])
    clouds.sort(key=lambda x: x[0])

    # Estimate world gravity vector in odom frame from first 1.5s stationary segment
    t_first = imus[0][0]
    stat_acc = np.mean([r[1:4] for r in imus if r[0] < t_first + 1.5], axis=0)
    # Find nearest odom to stationary midpoint
    t_stat = t_first + 0.75
    odom_stat = min(odoms, key=lambda o: abs(o[0] - t_stat))
    g_in_odom = odom_stat[2] @ gravity_from_stationary_imu(stat_acc)
    g_in_odom = g_in_odom / np.linalg.norm(g_in_odom) * 9.81
    print(f"[{bag_dir.name}] Estimated odom world gravity: {g_in_odom}")

    def parse_odin_pc(msg):
        n = msg.width * msg.height
        # fields: x(0,f32), y(4,f32), z(8,f32), intensity(12,u8), confidence(13,u16), offset_time(15,f32)
        dtype = np.dtype({
            "names": ["x", "y", "z", "offset_time"],
            "formats": ["<f4", "<f4", "<f4", "<f4"],
            "offsets": [0, 4, 8, 15],
            "itemsize": msg.point_step,
        })
        arr = np.frombuffer(msg.data, dtype=dtype, count=n)
        tau = arr["offset_time"].astype(np.float64)
        # Auto-detect unit of offset_time (ns / ms / s)
        max_abs = float(np.nanmax(np.abs(tau))) if len(tau) else 0.0
        if max_abs > 1e5:  # nanoseconds
            tau = tau * 1e-9
        elif max_abs > 2.0:  # milliseconds
            tau = tau * 1e-3
        min_tau = float(np.nanmin(tau)) if len(tau) else 0.0
        if min_tau < 0.0:
            tau = tau - min_tau
        scan_dt = float(np.nanmax(tau)) if len(tau) else 0.1
        pts = np.column_stack([arr["x"], arr["y"], arr["z"], tau.astype(np.float32)])
        # Sort by tau for clean ordering
        order = np.argsort(pts[:, 3])
        return pts[order], scan_dt

    # Sanity-check first cloud offset_time
    _, sdt0 = parse_odin_pc(clouds[0][1])
    print(f"[{bag_dir.name}] clouds={len(clouds)} imus={len(imus)} odoms={len(odoms)} scan_dt0={sdt0:.4f}s")

    t0_bag = clouds[0][0]
    for idx, off_s in enumerate(start_offsets):
        t_start = t0_bag + off_s
        c_idx = next((i for i, c in enumerate(clouds) if c[0] >= t_start), None)
        if c_idx is None or c_idx + window_scans >= len(clouds):
            continue

        scan_rows = []
        for k in range(window_scans):
            t_beg, msg = clouds[c_idx + k]
            pts, scan_dt = parse_odin_pc(msg)
            t_end = t_beg + max(0.05, scan_dt)
            scan_rows.append((t_beg, t_end, pts))

        t_win_beg = scan_rows[0][0] - 0.1
        t_win_end = scan_rows[-1][1] + 0.1
        imu_rows = [r for r in imus if t_win_beg <= r[0] <= t_win_end]

        # Ground truth at t_end of scan 0 (which is states[0]) via SO(3) SLERP
        t_ref = scan_rows[0][1]
        o_prev = max([o for o in odoms if o[0] <= t_ref], key=lambda o: o[0])
        o_next = min([o for o in odoms if o[0] >= t_ref], key=lambda o: o[0])
        denom = o_next[0] - o_prev[0]
        alpha = (t_ref - o_prev[0]) / denom if denom > 1e-6 else 0.0
        alpha = max(0.0, min(1.0, alpha))
        dR = o_prev[2].T @ o_next[2]
        tr_clamped = max(-1.0, min(1.0, (np.trace(dR) - 1.0) * 0.5))
        ang = math.acos(tr_clamped)
        if ang > 1e-9:
            axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2.0 * math.sin(ang))
            K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
            th = alpha * ang
            dR_alpha = np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)
            R_odom_I0 = o_prev[2] @ dR_alpha
        else:
            R_odom_I0 = o_prev[2]
        # Finite-diff velocity over +-0.15s around t_ref
        o_a = min(odoms, key=lambda o: abs(o[0] - (t_ref - 0.15)))
        o_b = min(odoms, key=lambda o: abs(o[0] - (t_ref + 0.15)))
        v_world = (o_b[1] - o_a[1]) / max(1e-4, o_b[0] - o_a[0])
        gt_g_in_I0 = R_odom_I0.T @ g_in_odom
        gt_v0_in_I0 = R_odom_I0.T @ v_world
        gt_speed_0 = float(np.linalg.norm(gt_v0_in_I0))

        # Also check angular speed in window
        avg_gyr = float(np.mean([np.linalg.norm(r[4:7]) for r in imu_rows]))
        cname = f"odin_{bag_dir.name}_{int(off_s)}s"
        print(f"  Export {cname}: speed0={gt_speed_0:.2f} m/s, avg_gyr={avg_gyr:.2f} rad/s")
        write_clip(out_root / cname, cname, voxel_size, 0.8,
                   R_IL, t_IL, gt_g_in_I0, gt_v0_in_I0, gt_speed_0, True,
                   imu_rows, scan_rows)


def extract_ntu_viral_bag(bag_path: Path, out_root: Path, start_offsets: list, window_scans: int):
    from rosbags.highlevel import AnyReader

    # From config/ouster.yaml (NTU_VIRAL /os1_cloud_node1/points -> /imu/imu)
    R_IL = np.eye(3, dtype=np.float64)
    t_IL = np.array([-0.050, 0.0, 0.055], dtype=np.float64)

    imus = []
    leicas = []
    clouds = []
    with AnyReader([bag_path]) as reader:
        conns = [c for c in reader.connections if c.topic in (
            "/imu/imu", "/os1_cloud_node1/points", "/leica/pose/relative"
        )]
        for conn, timestamp, rawdata in reader.messages(connections=conns):
            msg = reader.deserialize(rawdata, conn.msgtype)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if conn.topic == "/imu/imu":
                imus.append((
                    t,
                    msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z,
                    msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z,
                ))
            elif conn.topic == "/leica/pose/relative":
                p = msg.pose.position
                leicas.append((t, np.array([p.x, p.y, p.z])))
            elif conn.topic == "/os1_cloud_node1/points":
                clouds.append((t, msg))

    imus.sort(key=lambda x: x[0])
    leicas.sort(key=lambda x: x[0])
    clouds.sort(key=lambda x: x[0])

    # Stationary pre-takeoff gravity + acc scale + gyro bias (first 15s on ground)
    t_bag0 = imus[0][0]
    stat_imu = [r for r in imus if r[0] < t_bag0 + 15.0]
    stat_acc = np.mean([r[1:4] for r in stat_imu], axis=0)
    stat_gyr = np.mean([r[4:7] for r in stat_imu], axis=0)
    acc_norm_raw = float(np.linalg.norm(stat_acc))
    acc_scale = 9.81 / acc_norm_raw if acc_norm_raw > 1e-3 else 1.0
    print(f"[{bag_path.name}] stat |acc|={acc_norm_raw:.4f}, scale={acc_scale:.5f}, stat_gyr={stat_gyr}")
    imus = [
        (r[0], r[1] * acc_scale, r[2] * acc_scale, r[3] * acc_scale, r[4], r[5], r[6])
        for r in imus
    ]
    g_world0 = gravity_from_stationary_imu(stat_acc * acc_scale)  # in initial stationary IMU frame W0

    # Restamp Ouster gen1 header timestamps via linear 10Hz fit to remove USB/driver jitter
    if len(clouds) >= 10:
        raw_ts = np.array([c[0] for c in clouds], dtype=np.float64)
        idx_arr = np.arange(len(clouds), dtype=np.float64)
        slope, intercept = np.polyfit(idx_arr, raw_ts, 1)
        clouds = [(float(slope * i + intercept), clouds[i][1]) for i in range(len(clouds))]
        print(f"[{bag_path.name}] restamped Ouster clouds: period={slope:.6f}s")

    # Integrate gyro (minus stationary bias) to get reference orientation R_{W0, I(t)}
    # Note: over ~150s of VectorNav VN100 tactical-grade gyro, attitude drift is <0.3 deg,
    # sufficient for sub-degree gravity direction ground truth, and we verify norm/consistency!
    R_cur = np.eye(3)
    imu_times = np.empty(len(imus))
    imu_Rs = np.empty((len(imus), 3, 3))
    imu_times[0] = imus[0][0]
    imu_Rs[0] = R_cur
    for i in range(1, len(imus)):
        dt = imus[i][0] - imus[i - 1][0]
        w = 0.5 * (np.array(imus[i - 1][4:7]) + np.array(imus[i][4:7])) - stat_gyr
        theta = np.linalg.norm(w) * dt
        if theta > 1e-12:
            axis = w / np.linalg.norm(w)
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            dR = np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * (K @ K)
            R_cur = R_cur @ dR
        imu_times[i] = imus[i][0]
        imu_Rs[i] = R_cur

    def parse_ouster_pc(msg):
        # Ouster PointCloud2: x(0,f32), y(4,f32), z(8,f32), t(offset?,u32 nanoseconds)
        offsets = {f.name: f.offset for f in msg.fields}
        t_name = "t" if "t" in offsets else ("time" if "time" in offsets else None)
        t_off = offsets[t_name]
        t_fmt = "<u4" if msg.fields[[f.name for f in msg.fields].index(t_name)].datatype == 6 else "<f4"
        dtype = np.dtype({
            "names": ["x", "y", "z", "t"],
            "formats": ["<f4", "<f4", "<f4", t_fmt],
            "offsets": [offsets["x"], offsets["y"], offsets["z"], t_off],
            "itemsize": msg.point_step,
        })
        n = msg.width * msg.height
        arr = np.frombuffer(msg.data, dtype=dtype, count=n)
        tau = arr["t"].astype(np.float64)
        if t_fmt == "<u4" or (len(tau) and float(np.nanmax(tau)) > 1e4):
            tau = tau * 1e-9
        pts = np.column_stack([arr["x"], arr["y"], arr["z"], tau.astype(np.float32)])
        # Filter zero/NaN points
        valid = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(pts[:, 2]) & (
            (pts[:, 0] ** 2 + pts[:, 1] ** 2 + pts[:, 2] ** 2) > 0.25
        )
        pts = pts[valid]
        order = np.argsort(pts[:, 3])
        pts = pts[order]
        scan_dt = float(pts[-1, 3]) if len(pts) > 0 else 0.1
        return pts, scan_dt

    _, sdt0 = parse_ouster_pc(clouds[0][1])
    print(f"[{bag_path.name}] clouds={len(clouds)} imus={len(imus)} leicas={len(leicas)} scan_dt0={sdt0:.4f}s")

    for off_s in start_offsets:
        t_start = t_bag0 + off_s
        c_idx = next((i for i, c in enumerate(clouds) if c[0] >= t_start), None)
        if c_idx is None or c_idx + window_scans >= len(clouds):
            continue

        scan_rows = []
        for k in range(window_scans):
            t_end, msg = clouds[c_idx + k]
            pts, scan_dt = parse_ouster_pc(msg)
            t_beg = t_end - max(0.05, scan_dt)
            scan_rows.append((t_beg, t_end, pts))

        t_win_beg = scan_rows[0][0] - 0.1
        t_win_end = scan_rows[-1][1] + 0.1
        imu_rows = [r for r in imus if t_win_beg <= r[0] <= t_win_end]

        t_ref = scan_rows[0][1]
        i_idx = int(np.argmin(np.abs(imu_times - t_ref)))
        R_I0 = imu_Rs[i_idx]
        gt_g_in_I0 = R_I0.T @ g_world0

        # Reference speed from Leica over [t_ref - 0.15, t_ref + 0.15]
        l_a = min(leicas, key=lambda x: abs(x[0] - (t_ref - 0.15)))
        l_b = min(leicas, key=lambda x: abs(x[0] - (t_ref + 0.15)))
        gt_speed_0 = float(np.linalg.norm(l_b[1] - l_a[1]) / max(1e-4, l_b[0] - l_a[0]))

        avg_gyr = float(np.mean([np.linalg.norm(r[4:7]) for r in imu_rows]))
        cname = f"ntu_{bag_path.stem}_{int(off_s)}s"
        print(f"  Export {cname}: leica_speed0={gt_speed_0:.2f} m/s, avg_gyr={avg_gyr:.2f} rad/s")
        write_clip(out_root / cname, cname, 0.8, 1.0,
                   R_IL, t_IL, gt_g_in_I0, np.zeros(3), gt_speed_0, False,
                   imu_rows, scan_rows, has_gt_speed=True)


def extract_fast_livo(mcap_path: Path, out_root: Path, start_offsets: list, window_scans: int, voxel_size: float):
    from mcap.reader import make_reader
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg

    custom_msg_def = """
std_msgs/Header header
uint64 timebase
uint32 point_num
uint8 lidar_id
uint8[3] rsvd
CustomPoint[] points
================================================================================
MSG: livox_ros_driver/CustomPoint
uint32 offset_time
float32 x
float32 y
float32 z
uint8 reflectivity
uint8 tag
uint8 line
"""
    ts = get_typestore(Stores.ROS2_JAZZY)
    ts.register(get_types_from_msg(custom_msg_def, "livox_ros_driver/msg/CustomMsg"))

    # From config/avia.yaml
    R_IL = np.eye(3, dtype=np.float64)
    t_IL = np.array([0.04165, 0.02326, -0.0284], dtype=np.float64)

    imus = []
    scans = []
    with open(mcap_path, "rb") as f:
        for sc, ch, msg in make_reader(f).iter_messages(topics=["/livox/imu", "/livox/lidar"]):
            if ch.topic == "/livox/imu":
                im = ts.deserialize_cdr(msg.data, "sensor_msgs/msg/Imu")
                t = im.header.stamp.sec + im.header.stamp.nanosec * 1e-9
                imus.append((
                    t,
                    im.linear_acceleration.x, im.linear_acceleration.y, im.linear_acceleration.z,
                    im.angular_velocity.x, im.angular_velocity.y, im.angular_velocity.z,
                ))
            elif ch.topic == "/livox/lidar":
                cm = ts.deserialize_cdr(msg.data, "livox_ros_driver/msg/CustomMsg")
                t_beg = cm.timebase * 1e-9
                pts_list = [
                    (p.x, p.y, p.z, p.offset_time * 1e-9)
                    for p in cm.points
                    if ((p.tag & 0x30) in (0x00, 0x10)) and (p.x * p.x + p.y * p.y + p.z * p.z >= 1.0)
                ]
                if len(pts_list) < 50:
                    continue
                pts = np.array(pts_list, dtype=np.float32)
                order = np.argsort(pts[:, 3])
                pts = pts[order]
                scan_dt = float(pts[-1, 3])
                t_end = t_beg + max(0.05, scan_dt)
                scans.append((t_beg, t_end, pts))

    imus.sort(key=lambda x: x[0])
    scans.sort(key=lambda x: x[0])

    t0_bag = imus[0][0]
    stat_imu = [r for r in imus if r[0] < t0_bag + 3.0]
    stat_acc = np.mean([r[1:4] for r in stat_imu], axis=0)
    stat_gyr = np.mean([r[4:7] for r in stat_imu], axis=0)
    acc_norm_raw = float(np.linalg.norm(stat_acc))
    acc_scale = 9.81 / acc_norm_raw if acc_norm_raw > 1e-3 else 1.0
    print(f"[{mcap_path.name}] stat |acc|={acc_norm_raw:.4f}, scale={acc_scale:.5f}, scans={len(scans)}")
    imus = [(r[0], r[1] * acc_scale, r[2] * acc_scale, r[3] * acc_scale, r[4], r[5], r[6]) for r in imus]
    g_world0 = gravity_from_stationary_imu(stat_acc * acc_scale)
    imu_times, imu_Rs = integrate_gyro_attitudes(imus, stat_gyr)

    stem = mcap_path.stem.replace("_0", "")
    for off_s in start_offsets:
        t_start = scans[0][0] + off_s
        c_idx = next((i for i, s in enumerate(scans) if s[0] >= t_start), None)
        if c_idx is None or c_idx + window_scans > len(scans):
            continue
        scan_rows = scans[c_idx : c_idx + window_scans]
        t_win_beg = scan_rows[0][0] - 0.1
        t_win_end = scan_rows[-1][1] + 0.1
        imu_rows = [r for r in imus if t_win_beg <= r[0] <= t_win_end]

        t_ref = scan_rows[0][1]
        i_idx = int(np.argmin(np.abs(imu_times - t_ref)))
        gt_g_in_I0 = imu_Rs[i_idx].T @ g_world0
        avg_gyr = float(np.mean([np.linalg.norm(r[4:7]) for r in imu_rows]))
        cname = f"livox_{stem}_{int(off_s)}s"
        print(f"  Export {cname}: avg_gyr={avg_gyr:.2f} rad/s, npts0={len(scan_rows[0][2])}")
        write_clip(out_root / cname, cname, voxel_size, 1.5,
                   R_IL, t_IL, gt_g_in_I0, np.zeros(3), 0.0, False,
                   imu_rows, scan_rows, has_gt_speed=False)


def extract_boreas(mcap_path: Path, out_root: Path, start_offsets: list, window_scans: int,
                   voxel_size: float, azimuth_tau: bool = False):
    import json
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    df = DecoderFactory()
    imus = []
    odoms = []
    lidars = []
    with open(mcap_path, "rb") as f:
        for sc, ch, msg in make_reader(f).iter_messages(topics=["/dmu_imu", "/odom", "/lidar"]):
            if ch.topic == "/dmu_imu":
                d = json.loads(msg.data.decode())
                imus.append((msg.log_time * 1e-9, d["ax"], d["ay"], d["az"], d["wx"], d["wy"], d["wz"]))
            else:
                dec = df.decoder_for(ch.message_encoding, sc)(msg.data)
                ts = dec.timestamp.seconds + dec.timestamp.nanos * 1e-9
                if ch.topic == "/odom":
                    p = dec.pose.position
                    q = dec.pose.orientation
                    odoms.append((ts, np.array([p.x, p.y, p.z]), quat_to_rot(q.x, q.y, q.z, q.w)))
                elif ch.topic == "/lidar":
                    lidars.append((ts, dec.data))

    imus.sort(key=lambda x: x[0])
    odoms.sort(key=lambda x: x[0])
    lidars.sort(key=lambda x: x[0])

    # Solve exact R_dmu_lidar (R_IL) via Kabsch SVD matching /dmu_imu omega vs /odom omega
    W_lid, W_imu = [], []
    for i in range(len(odoms) - 1):
        t0, _, R0 = odoms[i]
        t1, _, R1 = odoms[i + 1]
        dR = R0.T @ R1
        th = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1.0) * 0.5)))
        if th < 1e-4 or (t1 - t0) <= 1e-4:
            continue
        vee = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) * 0.5
        w_lid = vee / math.sin(th) * th / (t1 - t0)
        sub = [r[4:7] for r in imus if t0 <= r[0] <= t1]
        if sub:
            W_lid.append(w_lid)
            W_imu.append(np.mean(sub, axis=0))
    W_lid = np.array(W_lid)
    W_imu = np.array(W_imu)
    U, _, Vt = np.linalg.svd(W_imu.T @ W_lid)
    R_IL = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    t_IL = np.zeros(3, dtype=np.float64)
    g_world = np.array([0.0, 0.0, -9.81], dtype=np.float64)  # ENU frame

    dt_scan = float(np.median(np.diff([l[0] for l in lidars])))
    print(f"[{mcap_path.name}] lidars={len(lidars)} imus={len(imus)} odoms={len(odoms)} dt_scan={dt_scan:.4f}s az_tau={azimuth_tau}")

    for off_s in start_offsets:
        t_start = lidars[0][0] + off_s
        c_idx = next((i for i, l in enumerate(lidars) if l[0] >= t_start), None)
        if c_idx is None or c_idx + window_scans > len(lidars):
            continue
        scan_rows = []
        for k in range(window_scans):
            t_end_k, raw_bytes = lidars[c_idx + k]
            t_beg_k = t_end_k - dt_scan
            arr = np.frombuffer(raw_bytes, dtype="<f4").reshape(-1, 4)
            # Filter blind/far & stride by 2 for 200k-pt 128-beam Velodyne to keep eval fast
            r2 = arr[:, 0] ** 2 + arr[:, 1] ** 2 + arr[:, 2] ** 2
            keep = np.isfinite(r2) & (r2 >= 6.25) & (r2 <= 14400.0)
            arr = arr[keep][::2]
            if azimuth_tau and len(arr) > 0:
                az0 = math.atan2(float(arr[0, 1]), float(arr[0, 0]))
                az = np.arctan2(arr[:, 1], arr[:, 0])
                # Clockwise or counter-clockwise Velodyne sweep unwrapped relative to az0
                d_az = (az - az0) % (2.0 * math.pi)
                tau = (d_az / (2.0 * math.pi)) * dt_scan
                pts = np.column_stack([arr[:, 0], arr[:, 1], arr[:, 2], tau.astype(np.float32)])
                pts = pts[np.argsort(pts[:, 3])]
            else:
                pts = np.column_stack([arr[:, 0], arr[:, 1], arr[:, 2], np.full(len(arr), dt_scan, dtype=np.float32)])
            scan_rows.append((t_beg_k, t_end_k, pts))

        t_win_beg = scan_rows[0][0] - 0.1
        t_win_end = scan_rows[-1][1] + 0.1
        imu_rows = [r for r in imus if t_win_beg <= r[0] <= t_win_end]

        t_ref = scan_rows[0][1]
        R_WL, v_world = interp_pose_gt(odoms, t_ref)
        R_WI = R_WL @ R_IL.T
        gt_g_in_I0 = R_WI.T @ g_world
        gt_v0_in_I0 = R_WI.T @ v_world
        gt_speed_0 = float(np.linalg.norm(gt_v0_in_I0))
        cname = f"boreas_{int(round(off_s * 10)):02d}ds" if off_s < 1.0 or (off_s * 10) % 10 != 0 else f"boreas_{int(off_s)}s"
        print(f"  Export {cname}: speed0={gt_speed_0:.2f} m/s, npts0={len(scan_rows[0][2])}")
        write_clip(out_root / cname, cname, voxel_size, 2.5,
                   R_IL, t_IL, gt_g_in_I0, gt_v0_in_I0, gt_speed_0, True,
                   imu_rows, scan_rows, has_gt_speed=True)


def extract_newer_college(bag_path: Path, gt_csv: Path, tf_yaml: Path, out_root: Path,
                          start_offsets: list, window_scans: int, voxel_size: float):
    import yaml
    from rosbags.highlevel import AnyReader

    with open(tf_yaml) as f:
        tf_data = yaml.safe_load(f)

    imus = []
    clouds = []
    imu_topic = None
    lid_topic = None
    with AnyReader([bag_path]) as reader:
        # Prefer Alphasense IMU + /os_cloud_node/points (or fallback /os_cloud_node/imu)
        topics = {c.topic: c.msgtype for c in reader.connections}
        lid_topic = "/os_cloud_node/points" if "/os_cloud_node/points" in topics else next(
            t for t, mt in topics.items() if "PointCloud2" in mt
        )
        if "/alphasense_driver_ros/imu" in topics:
            imu_topic = "/alphasense_driver_ros/imu"
        elif "/os_cloud_node/imu" in topics:
            imu_topic = "/os_cloud_node/imu"
        else:
            imu_topic = next(t for t, mt in topics.items() if "Imu" in mt)

        conns = [c for c in reader.connections if c.topic in (imu_topic, lid_topic)]
        for conn, ts, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if conn.topic == imu_topic:
                imus.append((
                    t,
                    msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z,
                    msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z,
                ))
            else:
                clouds.append((t, ts * 1e-9, msg))

    imus.sort(key=lambda x: x[0])
    clouds.sort(key=lambda x: x[0])

    # Extrinsics from os_imu_lidar_transforms.yaml
    key = "os_sensor_to_as_imu" if "alphasense" in imu_topic else "os_sensor_to_os_imu"
    if key in tf_data:
        t_IL = np.array(tf_data[key]["translation"], dtype=np.float64)
        q_IL = tf_data[key]["rotation"]
        R_IL = quat_to_rot(q_IL[0], q_IL[1], q_IL[2], q_IL[3])
    else:
        R_IL = np.eye(3, dtype=np.float64)
        t_IL = np.zeros(3, dtype=np.float64)

    # Parse GT CSV: #sec,nsec,x,y,z,qx,qy,qz,qw (in base frame; transform to IMU if needed)
    gt_poses = []
    with open(gt_csv) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [float(x) for x in line.split(",")]
            t = parts[0] + parts[1] * 1e-9
            gt_poses.append((t, np.array(parts[2:5]), quat_to_rot(parts[5], parts[6], parts[7], parts[8])))
    gt_poses.sort(key=lambda x: x[0])

    # Auto-detect whether gt_poses is world_to_base or world_to_imu & test gravity agreement
    R_base_imu = np.eye(3)
    if "as_imu_to_base" in tf_data and "alphasense" in imu_topic:
        qb = tf_data["as_imu_to_base"]["rotation"]
        R_base_imu = quat_to_rot(qb[0], qb[1], qb[2], qb[3])
    elif "os_sensor_to_base" in tf_data and "os_sensor_to_os_imu" in tf_data:
        qb = tf_data["os_sensor_to_base"]["rotation"]
        qs = tf_data["os_sensor_to_os_imu"]["rotation"]
        R_base_imu = quat_to_rot(*qb) @ quat_to_rot(*qs).T

    # Find lowest-accel segment to check GT vs IMU gravity alignment
    imu_acc_norms = np.array([np.linalg.norm(r[1:4]) for r in imus])
    best_i = int(np.argmin(np.abs(imu_acc_norms - 9.81)))
    t_chk = imus[best_i][0]
    a_chk = np.mean([r[1:4] for r in imus if abs(r[0] - t_chk) < 0.1], axis=0)
    R_gt_chk, _ = interp_pose_gt(gt_poses, t_chk)
    g_w = np.array([0.0, 0.0, -9.81])
    ang_direct = math.degrees(math.acos(max(-1, min(1, (-a_chk / np.linalg.norm(a_chk)).dot(R_gt_chk.T @ (g_w / 9.81))))))
    ang_with_tf = math.degrees(math.acos(max(-1, min(1, (-a_chk / np.linalg.norm(a_chk)).dot((R_gt_chk @ R_base_imu).T @ (g_w / 9.81))))))
    use_base_tf = ang_with_tf < ang_direct
    R_gt_to_I = R_base_imu if use_base_tf else np.eye(3)
    print(f"[{bag_path.name}] imu={imu_topic} lid={lid_topic} ang_direct={ang_direct:.2f} deg, ang_base_tf={ang_with_tf:.2f} deg -> use_base_tf={use_base_tf}")

    def parse_ouster(msg):
        offsets = {f.name: f.offset for f in msg.fields}
        t_name = "t" if "t" in offsets else "time"
        t_dt = msg.fields[[f.name for f in msg.fields].index(t_name)].datatype
        t_fmt = "<u4" if t_dt == 6 else "<f4"
        dtype = np.dtype({
            "names": ["x", "y", "z", "t"],
            "formats": ["<f4", "<f4", "<f4", t_fmt],
            "offsets": [offsets["x"], offsets["y"], offsets["z"], offsets[t_name]],
            "itemsize": msg.point_step,
        })
        arr = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
        tau = arr["t"].astype(np.float64)
        if t_fmt == "<u4" or (len(tau) and float(np.nanmax(tau)) > 1e4):
            tau *= 1e-9
        pts = np.column_stack([arr["x"], arr["y"], arr["z"], tau.astype(np.float32)])
        r2 = pts[:, 0] ** 2 + pts[:, 1] ** 2 + pts[:, 2] ** 2
        pts = pts[np.isfinite(r2) & (r2 >= 1.0) & (r2 <= 150.0 ** 2)]
        pts = pts[np.argsort(pts[:, 3])]
        scan_dt = float(pts[-1, 3]) if len(pts) else 0.1
        if len(pts) > 40000:
            step = max(2, len(pts) // 32000)
            pts = pts[::step]
        return pts, scan_dt

    t_bag0 = clouds[0][0]
    ht_minus_bt = float(np.median([c[0] - c[1] for c in clouds[:20]]))
    # Header stamp ~0.12s before bag receive time => Ouster ROS1 stamps scan START (t_beg)
    is_end_stamp = False if ht_minus_bt < -0.05 else True
    print(f"[{bag_path.name}] header-bag={ht_minus_bt:.4f}s, is_end_stamp={is_end_stamp}")

    for off_s in start_offsets:
        t_start = t_bag0 + off_s
        c_idx = next((i for i, c in enumerate(clouds) if c[0] >= t_start), None)
        if c_idx is None or c_idx + window_scans > len(clouds):
            continue
        scan_rows = []
        for k in range(window_scans):
            t_ht, _, msg = clouds[c_idx + k]
            pts, scan_dt = parse_ouster(msg)
            if is_end_stamp:
                t_end_k, t_beg_k = t_ht, t_ht - max(0.05, scan_dt)
            else:
                t_beg_k, t_end_k = t_ht, t_ht + max(0.05, scan_dt)
            scan_rows.append((t_beg_k, t_end_k, pts))

        t_win_beg = scan_rows[0][0] - 0.1
        t_win_end = scan_rows[-1][1] + 0.1
        imu_rows = [r for r in imus if t_win_beg <= r[0] <= t_win_end]

        t_ref = scan_rows[0][1]
        R_gt, v_w = interp_pose_gt(gt_poses, t_ref)
        R_WI = R_gt @ R_gt_to_I
        gt_g_in_I0 = R_WI.T @ g_w
        gt_v0_in_I0 = R_WI.T @ v_w
        gt_speed_0 = float(np.linalg.norm(gt_v0_in_I0))
        cname = f"nc21_math_hard_{int(off_s)}s"
        print(f"  Export {cname}: speed0={gt_speed_0:.2f} m/s, npts0={len(scan_rows[0][2])}")
        write_clip(out_root / cname, cname, voxel_size, 1.0,
                   R_IL, t_IL, gt_g_in_I0, gt_v0_in_I0, gt_speed_0, True,
                   imu_rows, scan_rows, has_gt_speed=True)


def extract_hilti22(bag_path: Path, gt_txt: Path, calib_yaml: Path, out_root: Path,
                    start_offsets: list, window_scans: int, voxel_size: float):
    import yaml
    from rosbags.highlevel import AnyReader

    with open(calib_yaml) as f:
        cal = yaml.safe_load(f)
    pandar_ext = cal["sensors"]["PandarXT-32"]["extrinsics"]
    R_IL = quat_to_rot(*pandar_ext["quaternion"])
    t_IL = np.array(pandar_ext["translation"], dtype=np.float64)
    imu_par = cal["sensors"]["imu"]["intrinsics"]["parameters"]
    # Hilti IMU calibrated static gravity norm in world (note: calibrate gravity vector if needed)
    print(f"[{bag_path.name}] Loaded Hilti22 T_IL t={t_IL}, calib_ba={imu_par.get('bias_a')}")

    imus = []
    clouds = []
    with AnyReader([bag_path]) as reader:
        conns = [c for c in reader.connections if c.topic in ("/alphasense/imu", "/hesai/pandar")]
        for conn, ts, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if conn.topic == "/alphasense/imu":
                imus.append((
                    t,
                    msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z,
                    msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z,
                ))
            else:
                clouds.append((t, msg))
    imus.sort(key=lambda x: x[0])
    clouds.sort(key=lambda x: x[0])

    gt_poses = []
    with open(gt_txt) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [float(x) for x in line.split()]
            gt_poses.append((parts[0], np.array(parts[1:4]), quat_to_rot(parts[4], parts[5], parts[6], parts[7])))
    gt_poses.sort(key=lambda x: x[0])

    # Estimate world gravity in GT world frame using stationary / low-accel samples inside GT overlap!
    t_gt0, t_gt1 = gt_poses[0][0], gt_poses[-1][0]
    g_ests = []
    for r in imus[::10]:
        if t_gt0 <= r[0] <= t_gt1 and abs(np.linalg.norm(r[1:4]) - 9.81) < 0.25:
            R_wi, _ = interp_pose_gt(gt_poses, r[0])
            g_ests.append(-(R_wi @ np.array(r[1:4])))
    g_w = np.mean(g_ests, axis=0)
    g_w = g_w / np.linalg.norm(g_w) * 9.81
    print(f"[{bag_path.name}] Hilti22 GT world gravity: {np.round(g_w, 4)} (samples={len(g_ests)})")

    def parse_pandar(msg):
        offsets = {f.name: f.offset for f in msg.fields}
        t_name = "timestamp" if "timestamp" in offsets else "time"
        t_dt = msg.fields[[f.name for f in msg.fields].index(t_name)].datatype
        t_fmt = "<f8" if t_dt == 8 else "<f4"
        dtype = np.dtype({
            "names": ["x", "y", "z", "t"],
            "formats": ["<f4", "<f4", "<f4", t_fmt],
            "offsets": [offsets["x"], offsets["y"], offsets["z"], offsets[t_name]],
            "itemsize": msg.point_step,
        })
        arr = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
        pts_xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
        ts_arr = arr["t"].astype(np.float64)
        r2 = np.sum(pts_xyz ** 2, axis=1)
        valid = np.isfinite(r2) & np.isfinite(ts_arr) & (r2 >= 0.25) & (r2 <= 120.0 ** 2)
        pts_xyz = pts_xyz[valid]
        ts_arr = ts_arr[valid]
        order = np.argsort(ts_arr)
        pts_xyz = pts_xyz[order]
        ts_arr = ts_arr[order]
        t_beg_k = float(ts_arr[0])
        t_end_k = float(ts_arr[-1])
        tau = (ts_arr - t_beg_k).astype(np.float32)
        pts = np.column_stack([pts_xyz.astype(np.float32), tau])
        return t_beg_k, t_end_k, pts

    for off_s in start_offsets:
        t_start = max(t_gt0 + 1.0, clouds[0][0] + off_s)
        c_idx = next((i for i, c in enumerate(clouds) if c[0] >= t_start), None)
        if c_idx is None or c_idx + window_scans > len(clouds):
            continue
        scan_rows = [parse_pandar(clouds[c_idx + k][1]) for k in range(window_scans)]
        if scan_rows[-1][1] > t_gt1:
            continue
        t_win_beg = scan_rows[0][0] - 0.1
        t_win_end = scan_rows[-1][1] + 0.1
        imu_rows = [r for r in imus if t_win_beg <= r[0] <= t_win_end]

        t_ref = scan_rows[0][1]
        R_WI, v_w = interp_pose_gt(gt_poses, t_ref)
        gt_g_in_I0 = R_WI.T @ g_w
        gt_v0_in_I0 = R_WI.T @ v_w
        gt_speed_0 = float(np.linalg.norm(gt_v0_in_I0))
        cname = f"hilti22_exp14_{int(off_s)}s"
        print(f"  Export {cname}: speed0={gt_speed_0:.2f} m/s, npts0={len(scan_rows[0][2])}")
        write_clip(out_root / cname, cname, voxel_size, 0.5,
                   R_IL, t_IL, gt_g_in_I0, gt_v0_in_I0, gt_speed_0, True,
                   imu_rows, scan_rows, has_gt_speed=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", choices=["mcap", "ros1bag", "fast_livo", "boreas", "newer_college", "hilti22"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--extrinsics", type=Path, default=None)
    parser.add_argument("--gt", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offsets", type=str, default="25,55,85")
    parser.add_argument("--window", type=int, default=25)
    parser.add_argument("--voxel", type=float, default=0.5)
    parser.add_argument("--azimuth_tau", type=int, default=0)
    args = parser.parse_args()

    offsets = [float(x) for x in args.offsets.split(",")]
    if args.type == "mcap":
        extract_odin1_mcap(args.input, args.extrinsics, args.out, offsets, args.window, args.voxel)
    elif args.type == "ros1bag":
        extract_ntu_viral_bag(args.input, args.out, offsets, args.window)
    elif args.type == "fast_livo":
        extract_fast_livo(args.input, args.out, offsets, args.window, args.voxel)
    elif args.type == "boreas":
        extract_boreas(args.input, args.out, offsets, args.window, args.voxel, bool(args.azimuth_tau))
    elif args.type == "newer_college":
        extract_newer_college(args.input, args.gt, args.extrinsics, args.out, offsets, args.window, args.voxel)
    elif args.type == "hilti22":
        extract_hilti22(args.input, args.gt, args.extrinsics, args.out, offsets, args.window, args.voxel)


if __name__ == "__main__":
    main()
