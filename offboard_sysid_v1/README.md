# Hnuter 姿态辨识实验

PX4 负责位置、姿态、角速度控制和执行器分配。NUC 上的 `hnuter-offboard-sysid.service` 以 20 Hz 发布 `OffboardControlMode` 心跳，飞手切入并进入已解锁的 PX4 位置 Offboard 后，服务才发布 `TrajectorySetpoint`。本服务只有这两个 ROS 发布主题。

场景沿用 Hnuter 定制固件的接口。位置和偏航直接使用 PX4 的 NED 本地坐标与弧度，`jerk[0]`、`jerk[1]` 携带 FRD Roll/Pitch 目标弧度。场景文件采用 ENU/FLU 角度，发布时 Roll 同号、Pitch 反号。标准 PX4 的 `jerk` 只用于记录。联合锁位置和独立 Roll/Pitch 的实验依赖 Hnuter 扩展，部署前应在拆桨台架上用飞控内部姿态目标回读确认固件接收和符号。[PX4 Offboard](https://docs.px4.io/main/en/flight_modes/offboard) · [TrajectorySetpoint](https://docs.px4.io/main/en/msg_docs/TrajectorySetpoint)

## 操作

1. 上锁时用 `systemctl --user start hnuter-offboard-sysid.service` 启动。启动器检查已有 Offboard 发布者、定位与模式数据，并保存 6 kg 固件参数回读。使用原 NUC ROS 2 环境和定制 `px4_msgs`。
2. 实飞时由飞手手动起飞、悬停并切到 Offboard。拆桨台架上也可以手动解锁后切入位置 Offboard。服务以切入时的位置、高度和姿态作为初始设定值。进入实验目录运行 `python3 experiment.py start` 开始，运行 `python3 experiment.py status` 可查看状态。每次切入只接受一次开始请求。
3. S00～S15 使用 `scene.json` 的动作，位置、高度和航向固定。每段过渡至少 3 秒，按 Roll 8°/s 和 Pitch 6°/s 的上限延长。过渡后固定等待 3 秒，再连续采集 10 秒。结束后持续发布 S15 的水平姿态和进入时的位置参考。
4. `python3 experiment.py cancel` 中止采集并保持最后一帧设定值。飞手用模式开关切出 Offboard，服务随即停止发送设定值。运行中检测到摇杆介入、定位异常、估计器重置、发布间断或超出位置中止阈值时，服务停止心跳和设定值，由 PX4 当前 Offboard 丢失配置接管。
5. 落地上锁后用 `systemctl --user stop hnuter-offboard-sysid.service` 关闭本架服务。将对应 PX4 ULog 存为同一运行目录下的 `px4.ulg`。

## 数据

每次启动生成 `runs/sysid/<运行时间>/`。以 `session` 和 `action_id` 找到各动作，用 `phase == "RECORDING"` 选取采集段。

| 文件 | 数据 |
|---|---|
| `setpoints.jsonl` | 实际发布的 `TrajectorySetpoint`，包括场景动作、阶段、发送时间和当时的位置偏差 |
| `events.jsonl` | Offboard 进入和退出、场景阶段、完成及中止事件 |
| `px4_state_rx.jsonl` | PX4 位置、姿态、角速度、模式、遥控及对时消息和本机接收时间 |
| `odometry.jsonl` | FAST-LIO2 原始里程计、桥接候选和输入 PX4 的视觉里程计 |
| `scene.json`、`config/`、`recording_summary.json` | 场景快照、源码哈希、固件参数回读与各日志流频率、计数和丢行数 |
| `px4.ulg` | 从飞控下载的日志，用于分析飞控内部参考、实测响应和分配结果 |

联合分析时用 `TimesyncStatus` 建立 NUC 与 PX4 的时间关系，并用 Offboard 模式切换核对。ULog 中优先核对 `trajectory_setpoint`、实际由 Hnuter 控制器使用的姿态目标、`vehicle_attitude`、`vehicle_local_position`、`vehicle_angular_velocity`、`actuator_motors` 和 `actuator_servos`。日志话题及实例以本机固件实际输出为准。[PX4 ULog 配置](https://docs.px4.io/main/en/dev_log/logging)

`hnuter_external_sysid_hardware.py`、`hnuter_external_direct_drcda_v2_hardware.py` 和 `verify_sysid.py` 对应历史外部控制器和它的日志复算。当前服务入口是 `px4_sysid_publisher.py`。
