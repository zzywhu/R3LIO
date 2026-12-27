<div align="center">
  <h1>R³LIO: Robust Reflectivity-Assisted Rotating LiDAR-Inertial
  Odometry for Degenerate and Unstructured Environments</h1>
  <p><strong><i>ISPRS Journal of Photogrammetry and Remote Sensing, 239 (2026), 436–452</i></strong></p>
  <br>

  <a href="https://github.com/zzywhu/R3LIO">
    <img src="https://img.shields.io/badge/Code-GitHub-black?logo=github" alt="Code">
  </a>
  <a href="https://doi.org/10.1016/j.isprsjprs.2026.06.012">
    <img src="https://img.shields.io/badge/DOI-10.1016%2Fj.isprsjprs.2026.06.012-blue" alt="Paper DOI">
  </a>
</div>
<br>

Official implementation of **R³LIO**, a robust and accurate mobile mapping system built upon an iterative error-state Kalman filter (IESKF), targeting a low-cost rotating LiDAR setup (a 16-channel LiDAR actuated by a motor to continuously scan a full FoV).

## Quick Start

### Offline bag export for EasyColor

From the workspace root, run the following command with a new scene name.
Omit the name to use the bag filename without its extension.

```bash
./bag_to_easycolor.py /path/to/your.bag SceneName
```

The exporter reads ROS 1 topics `/ZG/lidar`, `/ZG/IMU_data` and `/ZG/Motor`
directly. It needs no ROS master, playback or RViz. It uses the real device
settings in `src/Rot_SLAM/config/params.yaml` and `equipment_param.txt`.
The offline converter uses IKFoM with VoxelMap by default (`matchMethod: 1`).
It does not start loop detection or apply pose-graph corrections.

Look under `src/Rot_SLAM/output/SceneName/` for the following files.

- `all_pcd_body/<scan_end_timestamp>.pcd` preserves the device-frame
  coordinates used by the original R3LIO exporter. Each motion-compensated
  point is transformed by `T_GI * T_IL`, including the GNSS lever arm.
- `lidar_poses.txt` contains each frontend LiDAR pose `T_WL = T_WI * T_IL`
  in TUM order `timestamp tx ty tz qx qy qz qw`. This is the historical
  EasyColor convention. The point coordinates and pose use different origins.
- `r3lio.log` records processing and frame counts.

The converter skips initialization and the map seed scan, then writes a PCD
for each frontend pose. It checks sorted timestamps (six decimals for file
names and five for poses), quaternion norms, point counts and finite values.
It refuses existing scene directories. Image extraction is separate.

### Real-world launch

On this Noetic workstation, `./build_bag.sh` builds both `r3lio_bag` and
the live `ZGSlamRosTest` node. It uses GTSAM 4.0.0 and libpcap development
files under `.deps/`, system PCL, Eigen, Ceres, yaml-cpp and ONNX Runtime.
Reloc and simulation are excluded from this device build.

To enable reflectivity constraints, set `useintensity: true` in
[`params.yaml`](src/Rot_SLAM/config/params.yaml) with `matchMethod: 1`
(VoxelMap) and `updatemethod: 0` (IKFoM). Keep `usemutiview: true` for all
three views. The Gazebo demo uses geometric constraints only.

After building, run the following in a terminal.

```bash
cd ~/R3LIO
source devel/setup.bash
roslaunch rigelslam_rot run.launch
```

Add `rviz:=false` for a headless run. The node subscribes to `/ZG/lidar`,
`/ZG/IMU_data` and `/ZG/Motor`. For playback in a second ROS terminal,
wait for all three subscribers before starting the recording. Restrict the
topics so the player does not wait for unused streams such as camera metadata.

```bash
rosbag play --wait-for-subscribers -d 1 --queue=2000 /path/to/your.bag \
  --topics /ZG/lidar /ZG/IMU_data /ZG/Motor
```

The device build saves `BAdata/all_pcd_body/` and `BAdata/lidar_poses.txt`
under a new `src/Rot_SLAM/output/live_*/` directory per launch.
Use `output_dir:="/absolute/path/to/new_run"` to choose a different new
directory. The node refuses an existing directory to protect previous runs.

Test on self-recorded sequences:

<table align="center">
  <tr>
    <td align="center" width="50%"><strong><em>“Building“</em> sequence<strong></td>
    <td align="center" width="50%"><strong><em>“IndustrialPark“</em> sequence<strong></td>
  </tr>
  <tr>
    <td align="center"><img src="src/Rot_SLAM/demo/robust/building.gif" alt="Building" width="380"></td>
    <td align="center"><img src="src/Rot_SLAM/demo/robust/park.gif" alt="Park" width="380"></td>
  </tr>
  <tr>
    <td align="center" width="50%"><strong><em>“ParkingLot“</em> sequence<strong></td>
    <td align="center" width="50%"><strong><em>“OpenSpace“</em> sequence<strong></td>
  </tr>
  <tr>
    <td align="center"><img src="src/Rot_SLAM/demo/robust/parkinglot.gif" alt="Parking Lot" width="380"></td>
    <td align="center"><img src="src/Rot_SLAM/demo/robust/space.gif" alt="Space" width="380"></td>
  </tr>
  <tr>
    <td align="center" width="50%"><strong><em>“CampusLoop“</em> sequence<strong></td>
    <td align="center" width="50%"><strong><em>“Curved Tunnel“</em> sequence<strong></td>
  </tr>
  <tr>
    <td align="center"><img src="src/Rot_SLAM/demo/robust/street.gif" alt="Street" width="380"></td>
    <td align="center"><img src="src/Rot_SLAM/demo/robust/tunnel.gif" alt="Tunnel" width="380"></td>
  </tr>
</table>


### Simulation

After the device build, compile the ROS Noetic / Gazebo Classic packages and the Sim frontend from the repository root.

```bash
source /opt/ros/noetic/setup.bash
catkin_make --build build_sim -DCATKIN_DEVEL_PREFIX="$PWD/devel_sim" \
  -DCATKIN_WHITELIST_PACKAGES='scout_gazebo;velodyne_description;velodyne_gazebo_plugins' \
  -DCMAKE_BUILD_TYPE=Release -j3
cmake -S src/Rot_SLAM -B build -DR3LIO_BUILD_SIM=ON \
  -Dscout_gazebo_DIR="$PWD/devel_sim/share/scout_gazebo/cmake"
cmake --build build --target Sim -j3
```

In each terminal, load both workspaces.

```bash
cd ~/R3LIO
source devel_sim/setup.bash
source devel/setup.bash --extend
export LD_LIBRARY_PATH="$PWD/.deps/lib:/usr/local/lib:$LD_LIBRARY_PATH"
export GAZEBO_PLUGIN_PATH="$PWD/devel_sim/lib:$GAZEBO_PLUGIN_PATH"
```

```bash
# Terminal 1
roslaunch scout_gazebo test.launch motor_speed:=1.57
# Terminal 2
roslaunch rigelslam_rot run_sim.launch
```

Keep the chassis still during IMU initialization. Drive with `/cmd_vel`
(`geometry_msgs/Twist`). The motor holds its last speed in rad/s relative
to the chassis. Use zero to stop or a negative value to reverse.

```bash
rostopic pub -1 /velodyne_spin_joint_velocity_controller/command std_msgs/Float64 "data: 1.57"
rostopic echo /velodyne_relative_angle  # sensor_msgs/JointState, rad and rad/s
```

<table align="center">
  <tr>
    <td align="center" width="50%"><strong>Scout and rotating VLP-16</strong></td>
    <td align="center" width="50%"><strong>R³LIO mapping in RViz</strong></td>
  </tr>
  <tr>
    <td align="center"><img src="src/Rot_SLAM/demo/simulation/gazebo.gif" alt="Scout driving with the rotating VLP-16" width="380"></td>
    <td align="center"><img src="src/Rot_SLAM/demo/simulation/sim.gif" alt="R³LIO scan registration and trajectory" width="380"></td>
  </tr>
</table>

#### Gazebo package sources

| Package | Upstream | Integration in R³LIO |
| --- | --- | --- |
| [scout_gazebo](src/scout_gazebo) | [ADDA-acx/scout_gazebo](https://github.com/ADDA-acx/scout_gazebo) | Scout chassis with a fixed IMU, tilted motor, balanced rotor and joint encoder. One skid-steer plugin drives the wheels. The default `lab.world` uses tuned ODE contact constraints. |
| [velodyne_simulator](src/velodyne_simulator) | [Dataspeed](https://bitbucket.org/dataspeedinc/velodyne_simulator) | Uses the VLP-16 model and ray plugin at 10 Hz with 440 horizontal samples. Sim transforms each snapshot at its timestamp using the measured shaft angle. |

## Dataset

The dataset release is currently being organized and will be available soon.

- **Self-recorded sequences**: coming soon
- **Simulation sequences**: coming soon

## Device Design

A rough structural design of the device is shown below.

<div align="center">
  <img src="src/Rot_SLAM/demo/device/structure.png" alt="Device structure" width="500">
</div>

The detailed SolidWorks design files are currently being organized and will be released soon.


## Citation

[Published paper](https://doi.org/10.1016/j.isprsjprs.2026.06.012)

```bibtex
@article{zhou2026r3lio,
  author  = {Zhou, Zhiyu and Gao, Zhi},
  title   = {{R$^{3}$LIO}: Robust reflectivity-assisted rotating {LiDAR}-inertial odometry for degenerate and unstructured environments},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  year    = {2026},
  volume  = {239},
  pages   = {436--452},
  doi     = {10.1016/j.isprsjprs.2026.06.012}
}
```

## Acknowledgments

We thank the [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) authors and the Gazebo package maintainers listed above for sharing their work.
