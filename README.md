# Hnuter · 无人机 NUC 调试与参数辨识

这份仓库用于在不同实验电脑上复查机载代码、对齐飞行版本、运行离线检查。2026-12-25 从两个项目的工作区选取源码，包含当时未提交的修改。原项目提交号只用于追溯，当前公开仓库使用独立历史。

| 任务 | 入口 | 版本边界 |
|---|---|---|
| 6 kg DRCDA 直控 | [Fast XY](offboard_v2_6kg_servo_delay_fast_xy/README.md) | 最新三维重心配平实验版，仅离线验证 |
| 复盘 12 月 22 日 | [主程序和三次运行参数](history/20261222) | 保留当日实际文件格式，不含日志与独立启动环境 |
| 姿态参数辨识 | [采集说明](offboard_sysid_v1/README.md) · [16 个动作](offboard_sysid_v1/scene.json) | PX4 控制，NUC 发布设定值 |
| 质量与重心拟合 | [离线脚本](日志诊断) | 按原始实验编号读取私有数据 |
| affy2 独立实验 | [Hardware Direct](DRCDA-Hardware-Direct/README.md) | 原包默认 **4.8 kg**，12 月 22 日机载曾改为 6 kg，不要混用 |

## 换一台实验电脑

在新电脑安装 Git 和 Python 3.11 或 3.12。以下命令在 Windows PowerShell 或 Linux 终端运行，部分 Linux 环境需要将 python 换为 python3。

```sh
git clone https://github.com/xinchenjiushi/hnuter-nuc-lab.git
cd hnuter-nuc-lab
python -m venv .venv
```

PowerShell 用 `.venv\Scripts\Activate.ps1`，Linux 用 `source .venv/bin/activate`。随后执行

```sh
python -m pip install -r requirements-offline.txt
python check_offline.py
```

离线检查不连接飞控，不启动 ROS。已有副本在切换电脑前用 `git status` 检查改动，提交并推送需要共享的代码。另一台电脑运行 `git pull --ff-only`。实验前记下 `git rev-parse HEAD`，保存工作区差异及实际运行参数。

## 连接原 NUC

若只换操作电脑，机载软件无需重新部署。使用新电脑自己的 SSH 密钥，经可信渠道核对主机指纹。在个人 SSH 配置中把机载地址和用户名设置为别名 `hnuter-nuc`。以下均为只读检查。

```sh
ssh hnuter-nuc 'hostname; date; systemctl --user list-units --all "hnuter-*"'
ssh hnuter-nuc 'journalctl --user -u hnuter-offboard-v2-6kg-servo-delay-fast-xy.service -n 40 --no-pager'
ssh hnuter-nuc 'ls -lt ~/hnuter_ctrl/offboard_v2_6kg_servo_delay_fast_xy/runs/xy15-low-gain-servo-delay-fast-xy'
```

进程 active 仅表示进程存在。再看最新日志时间、heartbeat_gate、state、fault 和接管状态。遇到 stale source state 先查对应话题的更新时间和时间同步。若控制器锁被占用，核对 R18、Direct 和其他发布者。不要删除锁或同时启动两个执行器发布者。

## 机载环境与版本

- 原机使用 ROS 2 Jazzy、匹配固件的 px4_msgs、已有 DDS 链路以及 ~/hnuter_ctrl 下的 Python 环境和 install/setup.bash。离线依赖清单不能重建整套机载环境。
- 公开副本把两个 systemd 单元改为用户相对路径。Fast XY 和 SysID 的 start.sh 读取 PX4_MSGS_SETUP。重新安装这两套服务时，在 NUC 的 `~/.config/hnuter/ros.env` 写入一行 `PX4_MSGS_SETUP=/实际工作区/install/setup.bash`，使用绝对路径。手动运行脚本时需在当前 shell 导出同名变量。已有 NUC 的原脚本没有被修改。
- 两个服务的目录分别对应 `~/hnuter_ctrl/offboard_v2_6kg_servo_delay_fast_xy` 和 `~/hnuter_ctrl/offboard_sysid_v1`。仓库没有自动部署或自动启动。更换版本前核对机型、质量、重心、舵机方向、限幅和退出行为。未验证版本先做拆桨台架检查。
- SysID 的入口为 launch.py → px4_sysid_publisher.py。verify_sysid.py 检查旧参考层，不能代替发布器与定制固件联调。该目录仍使用独立的 69 项旧快照，遇到新固件参数不一致需核实标定，勿绕过检查。
- 12 月 22 日 CUAV 7 Nano 的 ULog 55 对应 [f8a3ad8a](https://github.com/xinchenjiushi/PX4-Autopilot-Hnuter/tree/f8a3ad8ad46cd7dbed037b53e4d9d6d3b713a7fc)，56–65 对应 [cc328f7f](https://github.com/xinchenjiushi/PX4-Autopilot-Hnuter/tree/cc328f7fd1b19d1f9d80b36aaffc78aa3b3d1eb3)。固件源码另仓维护。

## 复现实验

12 月 22 日 Fast XY 主程序取自原提交 81a0d35，恢复 CRLF 后与当日机载 SHA256 完全一致。17:12 使用 75/150 ms、预测 100 ms。17:23 和 18:13 恢复四舵机 50 ms、纯延迟 5 ms、预测 260 ms。三个 JSON 以运行目录命名，时间为北京时间。复盘要配对同一次运行的文件。

当前 Fast XY 在 18:13 配置基础上增加 CG_3D 与 CG_Y，按 FRD 重心 (0.047, 0.010, −0.005) m 计算重力配平，移除接管时持续叠加的固定力矩差，保留世界系力偏置。启动时核对 71 项参数。PX4 偏航回读 5 N·m，Offboard 独立限幅 3 N·m。接管力矩连续性仍待验证。

## 私有数据另行转移

将 PX4 的 .ulg 放在 `实飞数据/px4日志/`，12 月 4 日 NUC 包解压到 `实飞数据/nuc日志/NUC_Flight_Logs_2026-12-04/`。先运行 `python 日志诊断/十二月辨识.py`，再按数据选择三架联合辨识、47 号重心验证或质量拟合。历史 11 月脚本的路径已改为实飞数据下的飞控日志与 NUC_20261127_control，先运行复算.py --cog，再跑 Offboard稳定段.py。脚本依赖对应编号的原始架次。

保存每架次的 tuning、runtime、firmware_params_live、事件和控制 CSV，并按飞控时间对齐 ULog。代码仓库不含原始日志、连接凭据、R18 权重或未核实的机载 R18 适配程序。

