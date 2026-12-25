#!/bin/bash
set -e
release="$(cd -- "$(dirname -- "$0")" && pwd)"
project="$HOME/hnuter_ctrl/Hnuter-Controller-main"
source /opt/ros/jazzy/setup.bash
source "$HOME/hnuter_ctrl/install/setup.bash"
source "${PX4_MSGS_SETUP:?Set PX4_MSGS_SETUP to the absolute px4_msgs install/setup.bash path}"
exec "$HOME/hnuter_ctrl/bin/python" -u "$release/launch.py" "$@"
