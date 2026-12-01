#!/usr/bin/env python3
"""Evaluate closed-loop TUM trajectory against ground truth via SE(3) Umeyama APE."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


def quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (xyzw) to a 3x3 rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def load_tum(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load TUM trajectory file (t x y z qx qy qz qw)."""
    stamps: List[float] = []
    positions: List[List[float]] = []
    quats: List[List[float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 8:
                continue
            vals = [float(x) for x in parts[:8]]
            if not all(math.isfinite(v) for v in vals):
                continue
            stamps.append(vals[0])
            positions.append(vals[1:4])
            quats.append(vals[4:8])
    if not stamps:
        return np.empty((0,)), np.empty((0, 3)), np.empty((0, 4))
    order = np.argsort(np.array(stamps, dtype=np.float64))
    return (
        np.array(stamps, dtype=np.float64)[order],
        np.array(positions, dtype=np.float64)[order],
        np.array(quats, dtype=np.float64)[order],
    )


def associate_timestamps(
    t_est: np.ndarray,
    t_gt: np.ndarray,
    max_diff: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor 1-to-1 timestamp matching within max_diff seconds."""
    if len(t_est) == 0 or len(t_gt) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    idx_hi = np.searchsorted(t_gt, t_est)
    est_idx: List[int] = []
    gt_idx: List[int] = []
    for i, t in enumerate(t_est):
        cand = []
        if idx_hi[i] < len(t_gt):
            cand.append((abs(t_gt[idx_hi[i]] - t), int(idx_hi[i])))
        if idx_hi[i] > 0:
            cand.append((abs(t_gt[idx_hi[i] - 1] - t), int(idx_hi[i] - 1)))
        best_dt, best_j = min(cand, key=lambda x: x[0])
        if best_dt <= max_diff:
            est_idx.append(i)
            gt_idx.append(best_j)
    return np.array(est_idx, dtype=np.int64), np.array(gt_idx, dtype=np.int64)


def umeyama_se3(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute rigid SE(3) alignment (R, t) minimizing sum ||R * src_i + t - dst_i||^2."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    s_c = src - mu_s
    d_c = dst - mu_d
    cov = (d_c.T @ s_c) / float(len(src))
    u, _, vt = np.linalg.svd(cov)
    d = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        d[2, 2] = -1.0
    rot = u @ d @ vt
    trans = mu_d - rot @ mu_s
    return rot, trans


def path_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def evaluate_ape(
    est_path: Path,
    gt_path: Path,
    max_diff: float = 0.05,
    lever_arm: Optional[np.ndarray] = None,
) -> dict:
    t_est, p_est, q_est = load_tum(est_path)
    t_gt, p_gt, _ = load_tum(gt_path)
    idx_e, idx_g = associate_timestamps(t_est, t_gt, max_diff=max_diff)
    if len(idx_e) < 3:
        return {
            "ok": False,
            "n_est": int(len(t_est)),
            "n_gt": int(len(t_gt)),
            "n_matched": int(len(idx_e)),
            "reason": "insufficient matched poses",
        }

    p_e = p_est[idx_e].copy()
    if lever_arm is not None and np.linalg.norm(lever_arm) > 0.0:
        for k, ei in enumerate(idx_e):
            rot_wi = quat_to_rotmat(*q_est[ei])
            p_e[k] = p_e[k] + rot_wi @ lever_arm

    p_g = p_gt[idx_g]
    rot_align, trans_align = umeyama_se3(p_e, p_g)
    p_e_aligned = (rot_align @ p_e.T).T + trans_align
    errs = np.linalg.norm(p_e_aligned - p_g, axis=1)

    t_m = t_est[idx_e]
    return {
        "ok": True,
        "n_est": int(len(t_est)),
        "n_gt": int(len(t_gt)),
        "n_matched": int(len(idx_e)),
        "duration_s": float(t_m[-1] - t_m[0]),
        "gt_len_m": path_length(p_g),
        "est_len_m": path_length(p_e_aligned),
        "rmse_m": float(np.sqrt(np.mean(errs ** 2))),
        "mean_m": float(np.mean(errs)),
        "median_m": float(np.median(errs)),
        "max_m": float(np.max(errs)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute SE(3) Umeyama APE RMSE on TUM files.")
    parser.add_argument("--est", required=True, type=Path, help="Estimated trajectory (.tum)")
    parser.add_argument("--gt", required=True, type=Path, help="Ground-truth trajectory (.tum)")
    parser.add_argument("--max_diff", type=float, default=0.05, help="Max timestamp diff (s)")
    parser.add_argument("--lever_arm", type=float, nargs=3, default=None, help="Optional body lever arm x y z (m)")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    la = np.array(args.lever_arm, dtype=np.float64) if args.lever_arm is not None else None
    res = evaluate_ape(args.est, args.gt, max_diff=args.max_diff, lever_arm=la)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        if not res["ok"]:
            print(f"FAIL: {res['reason']} (est={res['n_est']}, gt={res['n_gt']}, matched={res['n_matched']})")
            return 1
        print(
            f"n={res['n_matched']}/{res['n_est']} dur={res['duration_s']:.1f}s "
            f"len_gt={res['gt_len_m']:.1f}m len_est={res['est_len_m']:.1f}m | "
            f"RMSE={res['rmse_m']:.3f}m mean={res['mean_m']:.3f}m med={res['median_m']:.3f}m max={res['max_m']:.3f}m"
        )
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
