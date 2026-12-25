#!/usr/bin/env bash
# Hnuter hardware direct control. No vehicle commands are issued by the node.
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
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export HNUTER_LOG_DIR="${HNUTER_LOG_DIR:-$PWD/hnuter_logs}"
exec python3 -B "$PWD/drcda_offboard.py" "$@"
