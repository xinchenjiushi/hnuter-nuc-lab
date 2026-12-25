#!/usr/bin/env bash
# No rclpy.init or device interaction. ROS message classes are imported for type checks.
set -e
cd -- "$(dirname -- "$0")"
if [[ -z "${ROS_DISTRO:-}" && -f /opt/ros/jazzy/setup.bash ]]; then
    source /opt/ros/jazzy/setup.bash
fi
if [[ -n "${PX4_WS:-}" ]]; then
    source "$PX4_WS/install/local_setup.bash"
elif [[ -f "$HOME/px4_ws_ros2/install/local_setup.bash" ]]; then
    source "$HOME/px4_ws_ros2/install/local_setup.bash"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HNUTER_LOG_DIR="$(mktemp -d /tmp/drcda-offline-check-XXXXXX)"
export ROS_LOG_DIR="$HNUTER_LOG_DIR/ros"
exec python3 -B -m pytest -q -s -p no:cacheprovider tests
