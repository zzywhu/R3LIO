#!/usr/bin/python3
"""Convert a ZG LiDAR bag to the original EasyColor scans and frontend LiDAR poses."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "src/Rot_SLAM"
NODE = ROOT / "devel/lib/rigelslam_rot/r3lio_bag"


def validate(data):
    poses = np.loadtxt(data / "lidar_poses.txt", ndmin=2)
    if (not len(poses) or poses.shape[1] != 8 or not np.isfinite(poses).all()
            or np.any(np.diff(poses[:, 0]) <= 0)
            or np.any(abs(np.linalg.norm(poses[:, 4:], axis=1) - 1) > 1e-5)):
        raise ValueError("Invalid TUM trajectory")
    folder = data / "all_pcd_body"
    files = sorted(folder.glob("*.pcd"), key=lambda p: float(p.stem))
    if len(files) != len(poses):
        raise ValueError("Scan and pose counts differ")
    # Original R3LIO rounds file names to 6 decimals and TUM rows to 5.
    times = np.array([float(p.stem) for p in files])
    if (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or np.any(np.abs(times - poses[:, 0]) > 6e-6)):
        raise ValueError("Scan timestamps do not match the frontend trajectory")
    total = 0
    for path in files:
        with path.open("rb") as stream:
            header = {}
            for line in iter(stream.readline, b""):
                parts = line.split()
                if not parts or parts[0] == b"#":
                    continue
                header[parts[0]] = parts[1:]
                if parts[0] == b"DATA":
                    break
            fields = header[b"FIELDS"]
            count = int(header[b"POINTS"][0])
            if (header[b"DATA"] != [b"binary"] or count <= 0
                    or fields[:4] != [b"x", b"y", b"z", b"intensity"]
                    or header[b"SIZE"] != [b"4"] * len(fields)
                    or header[b"TYPE"] != [b"F"] * len(fields)
                    or header[b"COUNT"] != [b"1"] * len(fields)):
                raise ValueError(f"Unexpected PCD header in {path}")
            points = np.fromfile(stream, dtype="<f4")
            if (points.size != count * len(fields)
                    or not np.isfinite(points.reshape(count, -1)[:, :4]).all()):
                raise ValueError(f"Truncated or nonfinite point cloud in {path}")
            total += count
    return len(poses), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, help="ROS1 .bag with /ZG/lidar, /ZG/IMU_data, /ZG/Motor")
    parser.add_argument("scene", nargs="?", help="scene folder in src/Rot_SLAM/output (default: bag stem)")
    args = parser.parse_args()
    bag = args.bag.expanduser().resolve()
    scene = args.scene if args.scene is not None else bag.stem
    if scene in ("", ".", "..") or Path(scene).name != scene:
        parser.error("Use a scene name without slashes")
    out = PACKAGE / "output" / scene
    if not NODE.is_file():
        parser.error("Run ./build_bag.sh first")
    if not bag.is_file():
        parser.error(f"Bag not found: {bag}")
    if out.exists():
        parser.error(f"Refusing to overwrite {out}. Specify a new output directory.")
    env = os.environ.copy()
    # rosbag_storage locates its plugins through rospack, even without roscore.
    env.update(ROS_DISTRO="noetic", ROS_VERSION="1",
               ROS_PACKAGE_PATH="/opt/ros/noetic/share",
               CMAKE_PREFIX_PATH="/opt/ros/noetic")
    env["PATH"] = "/opt/ros/noetic/bin:/usr/bin:/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([
        str(ROOT / "devel/lib"), str(ROOT / ".deps/lib"), "/opt/ros/noetic/lib",
        "/opt/ros/noetic/lib/x86_64-linux-gnu", "/usr/local/lib",
        env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "1"
    start = time.monotonic()
    out.mkdir(parents=True)
    log = out / "r3lio.log"
    print(f"[R3LIO] {bag}\n[R3LIO] log {log}", flush=True)
    with tempfile.TemporaryDirectory(prefix=".work-", dir=out) as tmp:
        work = Path(tmp) / "run"
        command = [NODE, bag, PACKAGE, work]
        with log.open("wb") as f, subprocess.Popen(
                command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                f.write(line)
                if line.startswith(b"[R3LIO]"):
                    f.flush()
                    print(line.decode(errors="replace").rstrip(), flush=True)
        if proc.returncode:
            raise RuntimeError(f"Conversion exited with {proc.returncode}. See {log}")
        data = work / "BAdata"
        frames, points = validate(data)
        for name in ("all_pcd_body", "lidar_poses.txt"):
            (data / name).rename(out / name)
    print(f"[R3LIO] Verified {frames} pairs, {points:,} points in {time.monotonic()-start:.1f}s")
    print(out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(f"[R3LIO] {exc}")
