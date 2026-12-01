#!/usr/bin/env python3
"""Plot D-LI-Init state log (Log/Li_D_init_fastlio.txt): velocity, gyro bias, and gravity."""

import argparse
from pathlib import Path
import numpy as np


def main() -> None:
    default_input = Path(__file__).resolve().parent.parent / "Log" / "Li_D_init_fastlio.txt"
    parser = argparse.ArgumentParser(
        description="Plot D-LI-Init velocity, gyroscope bias, and gravity estimates."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help="Path to Li_D_init_fastlio.txt (default: ../Log/Li_D_init_fastlio.txt)",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional path to save the figure (runs headless with Agg backend).",
    )
    args = parser.parse_args()

    if args.save is not None:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.loadtxt(args.input)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 10:
        raise ValueError(
            f"Expected at least 10 columns (time, vx..vz, bgx..bgz, gx..gz), got {data.shape[1]}"
        )

    t = data[:, 0] - data[0, 0]
    vel = data[:, 1:4]
    bg = data[:, 4:7]
    grav = data[:, 7:10]
    grav_norm = np.linalg.norm(grav, axis=1)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(t, vel[:, 0], label="vx", linewidth=1.3)
    axes[0].plot(t, vel[:, 1], label="vy", linewidth=1.3)
    axes[0].plot(t, vel[:, 2], label="vz", linewidth=1.3)
    axes[0].set_ylabel("Velocity (m/s)")
    axes[0].set_title("D-LI-Init State Convergence")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right")

    axes[1].plot(t, bg[:, 0], label="bg_x", linewidth=1.3)
    axes[1].plot(t, bg[:, 1], label="bg_y", linewidth=1.3)
    axes[1].plot(t, bg[:, 2], label="bg_z", linewidth=1.3)
    axes[1].set_ylabel("Gyro Bias (rad/s)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right")

    axes[2].plot(t, grav[:, 0], label="g_x", linewidth=1.3)
    axes[2].plot(t, grav[:, 1], label="g_y", linewidth=1.3)
    axes[2].plot(t, grav[:, 2], label="g_z", linewidth=1.3)
    axes[2].plot(t, grav_norm, "--", color="black", label="||g||", linewidth=1.2)
    axes[2].set_xlabel("Relative Time (s)")
    axes[2].set_ylabel("Gravity (m/s^2)")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend(loc="upper right")

    fig.tight_layout()

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=150)
        print(f"Saved plot to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
