# Habitat + ROS 2 桥接使用说明

> 定位：仿真辅助工具 —— 用 ROS 2 的 `/cmd_vel` 驱动 Habitat 场景中的移动机器人（差速运动学 + navmesh 防穿墙），
> 并把 RGB-D、位姿实时回传到 ROS 2 话题。用于阶段 6（IL/RL 数据采集/训练）与阶段 7（ROS 2 系统集成）。
>
> 程序本体位于 `/home/kk/habitat_ros_bridge/`（跨 Python 环境，独立于本仓库）；本文档是本仓库内的使用入口。

## 架构：为什么是两个进程

```
ROS 2 环境 (Python 3.12)                       Habitat conda 环境 (Python 3.9)
teleop / Nav2 ──▶ /cmd_vel ──▶ [ros_bridge_node.py] ──TCP 5678──▶ [habitat_worker.py] ──▶ habitat_sim
                                      ▲                                    │
                                      └── /habitat/{rgb,depth}/image_raw ◀──┘
                                          /habitat/pose, /habitat/odom
```

`habitat-sim 0.3.3` 只提供 Python 3.9 预编译包（nightly 最高到 3.11，没有 Linux 3.12），而本机 ROS 2 Jazzy 在 Python 3.12 上运行。
两者无法装进同一 Python 进程，因此用 **本地 TCP（127.0.0.1:5678）进程隔离**，协议为长度前缀 JSON + 二进制 RGB/Depth。

## 环境速查

| 组件 | 位置 | 说明 |
|---|---|---|
| Habitat conda 环境 | `conda env: habitat`（`/home/kk/miniconda3`） | Python 3.9；habitat-sim 0.3.3（headless+bullet）、habitat-lab 0.3.3 |
| ROS 2 环境 | `/home/kk/WorkBuddy/2026-12-19-21-45-06/.ros2-local/mamba_root/envs/ros2` | Python 3.12；ROS 2 Jazzy + `teleop_twist_keyboard` |
| 桥接程序 | `/home/kk/habitat_ros_bridge/` | worker / bridge 节点 / 启动脚本 / 测试 |
| 场景数据 | `/home/kk/habitat_data/versioned_data/habitat_test_scenes/` | 3 个测试场景（.glb + .navmesh） |

## 快速开始

**终端 A —— 启动桥接**（`start_bridge.sh` 会同时拉起 Habitat worker 与 ROS 2 桥接节点，前台运行）：

```bash
cd /home/kk/habitat_ros_bridge && ./start_bridge.sh
```

日志出现 `first frame published: rgb=320x240 ...` 即就绪（首次约需 2–3 秒加载场景）。
可选环境变量：`SCENE=<场景.glb>`、`PORT=5679`、`ROS_DOMAIN_ID=42`（默认 42，用于与其他 ROS 会话隔离）。

**终端 B —— 键盘控制**（所有终端必须使用同一个 `ROS_DOMAIN_ID`）：

```bash
export ROSENV=/home/kk/WorkBuddy/2026-12-19-21-45-06/.ros2-local/mamba_root/envs/ros2
source $ROSENV/setup.sh
export ROS_DOMAIN_ID=42
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

不想开键盘时，也可以直接发指令：

```bash
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}}"
```

## 话题与坐标系

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 订阅 | `/cmd_vel` | `geometry_msgs/msg/Twist` | `linear.x` 线速度 (m/s)、`angular.z` 角速度 (rad/s)，限幅 ±2.0 |
| 发布 | `/habitat/rgb/image_raw` | `sensor_msgs/msg/Image` | rgb8，320×240 |
| 发布 | `/habitat/depth/image_raw` | `sensor_msgs/msg/Image` | 32FC1，单位米 |
| 发布 | `/habitat/pose` | `geometry_msgs/msg/PoseStamped` | 平面位姿，z-up |
| 发布 | `/habitat/odom` | `nav_msgs/msg/Odometry` | pose + 当前 cmd_vel |

**坐标映射**（Habitat 为 y-up，发布前已转为 ROS 标准平面系 z-up）：

```text
x_ros = -z_hab      y_ros = -x_hab      z_ros = y_hab
yaw_ros = yaw_hab   （绕 +z，正值 = 左转；yaw=0 朝向 +x_ros）
```

因此 `linear.x > 0` 沿机器人当前朝向前进、`angular.z > 0` 左转；Habitat 内部初始朝向 -z，绕 +y 正旋转与其一致。

## 端到端验证

桥接运行中，在终端 B 执行（约 10 秒，自动测试：静止 2s → 前进 1.5s → 左转 2s → 前进 2s）：

```bash
source $ROSENV/setup.sh
export ROS_DOMAIN_ID=42
python /home/kk/habitat_ros_bridge/test_e2e.py
```

预期输出 `RESULT: PASS`（实测：`moved=0.969m, dyaw=2.000rad`，图像随动、depth 均值约 7.5m）。
渲染结果帧：`/home/kk/habitat_ros_bridge/e2e_final.png`。

> 若首轮报 `no data received from bridge`，多为 DDS 发现偏慢，重跑即可（脚本已等待 20s）。

## 场景切换

```bash
SCENE=/home/kk/habitat_data/versioned_data/habitat_test_scenes/apartment_1.glb ./start_bridge.sh
SCENE=/home/kk/habitat_data/versioned_data/habitat_test_scenes/van-gogh-room.glb ./start_bridge.sh
```

三个测试场景：`skokloster-castle.glb`（默认，38MB）、`apartment_1.glb`（50MB）、`van-gogh-room.glb`（22MB）。
同名 `.navmesh` 存在时会自动加载（防穿墙）。更大规模数据（HM3D / Replica / Matterport3D）按 habitat-sim 官方 `datasets_download` 获取。

## 内部协议（二次开发 / 调试）

worker 监听 TCP 127.0.0.1:5678，单客户端：

- 请求：`[4B len][JSON]`，`cmd` ∈ `step`(v, w, dt) / `reset` / `teleport`(x, z, yaw) / `ping` / `shutdown`
- 响应：`[4B total][4B header_len][header JSON][rgb uint8][depth float32]`，header 含 pose、形状、`snapped` 标记

`reset` 未通过 ROS 话题暴露，需要回到初始位姿时重启 `start_bridge.sh` 即可；若要长期使用，可在 `ros_bridge_node.py` 中加一个 service/话题转发。

## 排障清单

| 现象 | 处理 |
|---|---|
| 循环报 `worker not reachable, retrying` | worker 还没起来；先看终端 A 日志是否有加载错误 |
| `source setup.bash` 后 `ros2` 找不到 | 用 `source $ROSENV/setup.sh`（conda 环境生成的是 setup.sh） |
| 桥接节点收不到 `/cmd_vel` | 两端 `ROS_DOMAIN_ID` 不一致；统一 `export ROS_DOMAIN_ID=42` |
| 测试偶发收不到数据 | DDS 发现慢，重跑；或 `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` |
| 端口 5678 被占用 | `pkill -f '[h]abitat_worker.py'`，或 `PORT=5679 ./start_bridge.sh`（桥接节点会自动读同一 PORT 参数） |
| 残留进程 | `pkill -f '[r]os_bridge_node.py'`；`pkill -f '[h]abitat_worker.py'` |
| 仅单客户端 | 不要同时跑第二个 `ros_bridge_node.py` 连同一个 worker |
| import habitat 报 numpy/quaternion 错误 | 环境被 opencv 5.x 拉到了 numpy 2；需回到 `numpy==1.26.4` + `opencv-python-headless==4.11.0.86` |

**不要互换环境**：`habitat_worker.py` 只能用 conda `habitat`（Python 3.9）跑；`ros_bridge_node.py` 只能用 ROS 环境（Python 3.12）跑。

## 文件清单

| 文件 | 说明 |
|---|---|
| `/home/kk/habitat_ros_bridge/habitat_worker.py` | Habitat 端（py3.9）：运动学积分 + navmesh snap + RGB-D 渲染 |
| `/home/kk/habitat_ros_bridge/ros_bridge_node.py` | ROS 2 端（py3.12）：订阅 cmd_vel、发布图像/位姿/odom |
| `/home/kk/habitat_ros_bridge/start_bridge.sh` | 一键启动两个进程（默认 `ROS_DOMAIN_ID=42`） |
| `/home/kk/habitat_ros_bridge/test_e2e.py` | 端到端自动验证 |
| `/home/kk/habitat_ros_bridge/README.md` | 工具目录内的完整 README（与本文件同源） |
| `/home/kk/habitat_ros_bridge/e2e_final.png` | 验证渲染帧 |

## 与学习路线的关系

- **阶段 6（学习方法）**：`step(v,w,dt) → RGB-D/pose` 是天然的环境接口；可在此之上采集轨迹（专家 = 传统规划器）用于 BC/DAgger，或包装成 gym/gymnasium 接口跑 PPO。动作空间是连续 `(v, ω)`，与 ROS 侧一致。
- **阶段 7（系统集成）**：`/cmd_vel` + `/habitat/odom` + RGB-D 已就绪，可直接接入 `teleop_twist_keyboard` 或后续 Nav2；注意本仿真为简化差速运动学（无碰撞体动力学），后续到 Gazebo 做 sim-to-sim 验证时需对齐动作/观测/动力学三层 gap。
