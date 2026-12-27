#!/usr/bin/env bash
set -e
cd "$(dirname "$(realpath "$0")")"
export PATH=/opt/ros/noetic/bin:/usr/local/bin:/usr/bin:/bin
unset PYTHONHOME PYTHONPATH
source /opt/ros/noetic/setup.bash
export LD_LIBRARY_PATH="$PWD/.deps/lib:/usr/local/lib:$LD_LIBRARY_PATH"
cmake -S src/Rot_SLAM -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG -g0" \
  -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG -g0" \
  -DPYTHON_EXECUTABLE=/usr/bin/python3 -DPYTHON_LIBRARY=/usr/lib/x86_64-linux-gnu/libpython3.8.so \
  -DPYTHON_INCLUDE_DIR=/usr/include/python3.8 -DCATKIN_DEVEL_PREFIX="$PWD/devel" \
  -DR3LIO_DEVICE_ONLY=ON -DR3LIO_DEPS="$PWD/.deps" \
  -DGTSAM_DIR="$PWD/.deps/lib/cmake/GTSAM" -DCATKIN_ENABLE_TESTING=OFF
cmake --build build --target ZGSlamRosTest r3lio_bag --parallel "${JOBS:-5}"
