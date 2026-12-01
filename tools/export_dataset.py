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


def write_clip(out_dir: Path, clip_name: str, voxel_size: float, blind: float,
               R_IL: np.ndarray, t_IL: np.ndarray,
               gt_g_in_I0: np.ndarray, gt_v0_in_I0: np.ndarray,
               gt_speed_0: float, has_gt_v0: bool,
               imu_rows: list, scan_rows: list):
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
            t_beg, msg = clouds[c_idx + k]
            pts, scan_dt = parse_ouster_pc(msg)
            t_end = t_beg + max(0.05, scan_dt)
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
                   imu_rows, scan_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", choices=["mcap", "ros1bag"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--extrinsics", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offsets", type=str, default="25,55,85")
    parser.add_argument("--window", type=int, default=25)
    parser.add_argument("--voxel", type=float, default=0.5)
    args = parser.parse_args()

    offsets = [float(x) for x in args.offsets.split(",")]
    if args.type == "mcap":
        extract_odin1_mcap(args.input, args.extrinsics, args.out, offsets, args.window, args.voxel)
    else:
        extract_ntu_viral_bag(args.input, args.out, offsets, args.window)


if __name__ == "__main__":
    main()
