# robot

> 机器人算法基础 · 自学仓库
> 定位：**不是项目仓库，而是一本持续生长的「算法笔记本 + 可运行代码库」**。
> 目标：从数学与建模出发，逐步打通 **运动学 → 动力学 → 控制 → 规划 → 状态估计 → 学习方法** 全链路。

[![Language](https://img.shields.io/badge/language-Python%20%7C%20C%2B%2B-blue.svg)](https://isocpp.org/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![ROS](https://img.shields.io/badge/ROS2-Humble%20%7C%20Jazzy-22313C.svg)](https://docs.ros.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Last Commit](https://img.shields.io/badge/last%20commit-local-blue.svg)](#)

---

## 目录

- [仓库理念](#仓库理念)
- [能力地图](#能力地图)
- [学习路线（八阶段）](#学习路线八阶段)
- [目录结构](#目录结构)
- [环境与工具链](#环境与工具链)
- [工程与笔记规范](#工程与笔记规范)
- [资源清单](#资源清单)
- [里程碑与验收](#里程碑与验收)
- [每周节奏](#每周节奏)
- [参与方式](#参与方式)

---

## 仓库理念

三条原则，贯穿全部学习过程：

1. **先手推，再上代码。** 每一个算法都必须能徒手推导一遍公式，或至少能说清「输入是什么、输出是什么、为什么这样输出」。不会推导就先别写代码。
2. **每个知识点都要有可运行的最小验证。** 一个 `if __name__ == "__main__"` 的脚本 + 一张图 + 一段结论，胜过十页抄书笔记。
3. **结论必须标注证据强度。** 参考实现 / 论文 / 教材 / 个人推导 / 直觉猜测，分级记录，不把猜测写成结论。

> 与投资研究方法论一致：**数据佐证 + 跨源交叉验证 + 诚实标注证据强度**，这条同样适用于算法学习。

---

## 能力地图

```mermaid
flowchart LR
    A[数学与工具<br/>线代 / 概率 / 优化 / 李群] --> B[运动学<br/>运动建模 / 雅可比 / 奇异性]
    A --> C[动力学<br/>牛顿-欧拉 / 拉格朗日 / 递归算法]
    B --> D[控制<br/>PID / LQR / MPC / 稳定性]
    C --> D
    B --> E[规划<br/>采样 / 搜索 / 轨迹优化]
    C --> E
    D --> F[系统集成<br/>状态机 / 行为树 / ROS2]
    E --> F
    G[感知与估计<br/>滤波 / SLAM / 因子图] --> F
    D -.学习层.-> H[RL / IL / Sim2Real]
    E -.学习层.-> H
    F --> H
```

**两条并行主线：**
- **经典主线（主线）**：模型驱动 —— 可解释、可验证、可迁移到真实机器人。
- **学习主线（辅线）**：数据驱动 —— 从经典算法的「已知解」中学习先验，最终服务于经典框架的补强。

---

## 学习路线（八阶段）

> 每一阶段固定四个产出：**笔记（notes/）→ 代码（src/）→ 实验（experiments/）→ 复盘（reviews/）**。
> 未通过验收不进入下一阶段，允许回滚但不做「跳过」。

### 阶段 0 · 数学与工具链（2–3 周）

| 项 | 内容 |
|---|---|
| **目标** | 具备把几何/优化问题写成矩阵形式并求解的能力 |
| **核心概念** | 矩阵 SVD/QR/特征分解与秩亏、齐次坐标、最小二乘与伪逆、约束优化（KKT 直观理解）、数值稳定性、条件数 |
| **动手任务** | ① 手写 Rodrigues 公式与指数映射；② 用 SVD 实现刚体最近位姿（Kabsch）；③ 用数值微分验证雅可比 |
| **产出物** | `notes/00_math/`；`src/math/`（`so3.py`、`se3.py`、`lie_ops.py`） |
| **验收** | 能解释「为什么用李群而不是欧拉角」，并写出旋转的两种雅可比及各自适用场景 |
| **证据强度基线** | 教材 + 论文 + 数值验证三重对齐 |

### 阶段 1 · 运动学（3–4 周）

| 项 | 内容 |
|---|---|
| **目标** | 独立完成任意串联/并联机构的正逆解与雅可比推导 |
| **核心概念** | DH 参数与改进 DH、旋转表示（旋转向量/四元数/矩阵）、齐次变换链、雅可比（几何/解析）、奇异性与可操作度、冗余自由度与次优解 |
| **动手任务** | ① 2-DOF/3-DOF/6-DOF 机械臂建模与正解；② 数值微分验证解析雅可比；③ 绘制 6-DOF 工作空间与奇异性曲面 |
| **产出物** | `notes/01_kinematics/`；`src/kinematics/`（`forward_kinematics.py`、`jacobian.py`、`workspace.py`） |
| **验收** | 能手推 PUMA560 与 UR 系列 DH 表，并解释奇异构型下逆解为何不可解 |

### 阶段 2 · 动力学（4 周）

| 项 | 内容 |
|---|---|
| **目标** | 从 Newton–Euler 与 Lagrange 两条路径独立推导并互验 |
| **核心概念** | 质心与惯性张量、连杆坐标系（体坐标系 vs 空间坐标系）、递归 Newton–Euler（RNEA）、逆动力学与正动力学、Lagrangian 形式、能量的空间/体对称性 |
| **动手任务** | ① 实现 RNEA 逆动力学，与数值 Lagrangian 对比；② 实现复合刚体惯量算法求 M(q)；③ 验证能量守恒（M(q)q̈ + C 为反对称） |
| **产出物** | `notes/02_dynamics/`；`src/dynamics/`（`rnea.py`、`crbi.py`、`id.py`） |
| **验收** | 能推导单摆/双摆模型，并解释空间与体坐标系下惯量张量为何互为逆转置 |

### 阶段 3 · 控制（5–6 周）

| 项 | 内容 |
|---|---|
| **目标** | 从稳定性分析出发设计并验证控制器，而非调参凑效果 |
| **核心概念** | 稳定性（Lyapunov）、可控性/可观性、PID 与其稳定性边界、计算力矩法、逆动力学解耦、状态空间与 LQR、极点配置、轨迹优化与 MPC（NLP 视角）、约束处理与不可行性 |
| **动手任务** | ① 倒立摆 PID 整定 + 相图；② 计算力矩法 vs 独立 PD 对比；③ LQR 设计与闭环极点验证；④ 实现简化版 MPC（二次型代价）并与 LQR 对比 |
| **产出物** | `notes/03_control/`；`src/control/`（`pid.py`、`lqr.py`、`mpc.py`、`lyapunov.py`） |
| **验收** | 能用 Lyapunov 直接证明某闭环系统渐近稳定，而不是引用结论 |

### 阶段 4 · 运动规划（5 周）

| 项 | 内容 |
|---|---|
| **目标** | 理解规划问题的数学形式，并能在真实约束下做出可用规划 |
| **核心概念** | 配置空间与栅格/体积/几何地图、A\*/D\*/JPS、RRT/RRT\*、PRM、状态连接与路径平滑、SE(2)/SE(3) 上的规划、采样式最优性（渐近最优 vs 概率完备）、轨迹优化（CHOMP/STOMP/Elastic Band）、多机器人与动态障碍 |
| **动手任务** | ① 2D 栅格 A* 与 Dijkstra 对比；② RRT\* 收敛性实验（路径长度 vs 迭代数）；③ CHOMP 实现；④ 在 OMPL 中跑一遍 6DOF 机械臂规划 |
| **产出物** | `notes/04_planning/`；`src/planning/`（`astar.py`、`rrt_star.py`、`prm.py`、`chomp.py`） |
| **验收** | 能解释「完备性」与「最优性」的取舍，并说明为何采样法在窄通道中易失败 |

### 阶段 5 · 感知与状态估计（4–5 周）

| 项 | 内容 |
|---|---|
| **目标** | 理解「带噪声观测下如何估计真实状态」，并掌握 SLAM 框架 |
| **核心概念** | 传感器模型（LiDAR / IMU / 轮速 / 相机）、扩展卡尔曼（EKF / IEKF / ESKF）、无迹卡尔曼（UKF）、粒子滤波、因子图与 iSAM2、主动 SLAM 与回环检测、BA 优化视角 |
| **动手任务** | ① 手写 EKF 完整流程（含雅可比推导）；② 粒子滤波 PF 对比 EKF 在非线性强场景的表现；③ 因子图最小二乘后端实现；④ 在仿真中跑通 LIO/视觉 SLAM |
| **产出物** | `notes/05_estimation/`；`src/estimation/`（`ekf.py`、`ukf.py`、`pf.py`、`factor_graph.py`） |
| **验收** | 能推导 EKF 的雅可比与协方差传播公式，并解释发散的真实原因 |

### 阶段 6 · 学习方法（4 周，辅线）

| 项 | 内容 |
|---|---|
| **目标** | 理解 RL/IL 在机器人中的边界，而非盲目套用 |
| **核心概念** | MDP / POMDP、值函数与 Bellman 方程、策略梯度、Actor-Critic（PPO/SAC/TD3）、离线 RL、模仿学习（BC/DAgger）、模型学习与规划（MBRL）、Sim2Real 域随机化、探索与安全性 |
| **动手任务** | ① 手推 Bellman 方程与策略梯度；② Gymnasium 上实现 PPO 与 SAC 各一次；③ 在倒立摆上对比 LQR 与 SAC；④ 分析 Sim2Real 差距来源 |
| **产出物** | `notes/06_learning/`；`src/learning/`（`ppo.py`、`sac.py`、`bc.py`） |
| **已有示例** | 模块 `src/learning/mnist_cnn.py`（模型/数据/训练/评估/推理）+ 入口 `experiments/06_learning_mnist_cnn.py`：MNIST CNN 基线（3 epoch → 测试 99.38%，RTX 2060 约 60s；`--infer` 外部图片推理）+ `tests/test_mnist_cnn.py`（8 项单测） |
| **延伸实验** | `experiments/mnist_width_study/`：MNIST 三阶段系列（纯 NumPy 宽度消融 27 次训练 → 纯 NumPy im2col CNN 对比 39 次 → PyTorch LeNet 结构演进 12 次），带完整报告与全部原始指标，入口见该目录 `README.md` |
| **验收** | 能回答「在什么问题上 RL 会比经典控制更差，为什么」 |

### 阶段 7 · 系统集成与工程（4–6 周）

| 项 | 内容 |
|---|---|
| **目标** | 从单个算法走向可运行的完整机器人系统 |
| **核心概念** | ROS 2 节点/话题/服务/Action、TF 与坐标树、状态机与行为树、ros2_control、传感器驱动与时间同步、实时性与 QoS、日志与回放、参数调优与系统辨识 |
| **动手任务** | ① ROS 2 工作区搭建 + URDF/URDF 可视化；② 行为树驱动「导航到目标点」任务；③ 端到端 launch + 参数 YAML + rosbag 回放 |
| **产出物** | `notes/07_system/`；`ros2_ws/` |
| **验收** | 能在 Gazebo/仿真环境中完成一次可复现的端到端任务，并录制回放数据 |

---

## 目录结构

```text
robot/
├── README.md                  # 本文件：路线图与索引
├── notes/                     # 理论笔记（每阶段一个目录，Markdown）
│   ├── 00_math/               # 数学与工具链
│   ├── 01_kinematics/         # 运动学
│   ├── 02_dynamics/           # dynamics
│   ├── 03_control/            # 控制
│   ├── 04_planning/           # 规划
│   ├── 05_estimation/         # 感知与状态估计
│   ├── 06_learning/           # 学习方法
│   └── 07_system/             # 系统与工程
├── src/                       # 可运行算法实现（按主题分模块）
│   ├── math/                  # 旋转/李群/数值工具
│   ├── kinematics/             # 正逆解、雅可比
│   ├── dynamics/              # RNEA、CRBI
│   ├── control/               # PID、LQR、MPC
│   ├── planning/              # A*、RRT*、PRM、CHOMP
│   ├── estimation/            # EKF、UKF、PF、因子图
│   ├── learning/              # PPO、SAC、BC
│   └── system/                # 行为树、ROS2 封装
├── experiments/               # 实验脚本与配置（CLI + 日志 + 绘图，可复现入口）
│   ├── 06_learning_mnist_cnn.py
│   └── mnist_width_study/     # MNIST 三阶段系列：宽度消融 → CNN → LeNet（独立可复现工程）
├── tests/                     # 单元测试（pytest；不依赖下载与训练）
├── plots/                     # 图表输出（由 experiments 自动生成）
├── ros2_ws/                   # ROS 2 工作区（阶段 7）
├── docs/                      # 长期沉淀：术语表、公式速查、踩坑记录
├── tools/                     # 环境配置、绘图与仿真辅助脚本
├── requirements.txt           # Python 依赖
├── .pre-commit-config.yaml    # 代码格式化钩子
└── LICENSE                    # MIT
```

**命名约定**
- Python 文件与目录：`snake_case`；测试文件 `test_*.py`。
- 笔记文件：`NN_主题_小标题.md`，编号与阶段编号一致。
- 实验脚本：`<阶段>_<主题>_<一句话描述>.py`，可直接 `python experiments/...` 运行。

---

## 环境与工具链

### 核心依赖

```bash
# 系统依赖（Ubuntu 22.04 / 24.04）
sudo apt update && sudo apt install -y \
    git python3-pip python3-venv build-essential \
    ros-humble-desktop   # 或 jazzy，按系统版本选择

# Python 依赖
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 工具分工

| 层级 | 首选 | 备选 | 说明 |
|---|---|---|---|
| 线性代数 | NumPy / SciPy | Eigen (C++) | 所有矩阵运算的基础 |
| 优化 | SciPy / CasADi | Ceres / GTSAM | 轨迹优化、SLAM 后端 |
| 机器人建模 | **MATLAB Robotics Toolbox** | Pinocchio / Drake | Corke 工具箱上手最快，适合运动学验证 |
| 仿真 | Gazebo / MuJoCo | Isaac Sim、MuJoCo MJX | Isaac 用于强化学习与合成数据 |
| 可视化 | Matplotlib + Plotly | RViz、Foxglove | 图表与实时可视化 |
| 强化学习 | Gymnasium / Stable-Baselines3 | — | 统一 API，便于对照实验 |
| ROS 2 | Humble / Jazzy | — | 阶段 7 主力框架 |

> **推荐双轨验证**：核心算法先用 MATLAB/Python 快速验证正确性，再迁移到 C++（或反向），用数值结果对齐两侧输出。

---

## 工程与笔记规范

### 笔记模板

每篇笔记遵循统一结构，便于复盘：

```markdown
# 标题

> **阶段**：03_control  |  **日期**：YYYY-MM-DD  |  **证据强度**：充分 / 较强 / 有限 / 不足

## 1. 问题定义
（要解决什么，输入输出是什么）

## 2. 核心公式
（逐符号解释，不跳步）

## 3. 推导
（从假设到结论的完整链条）

## 4. 数值验证
（与数值解/库函数/文献值对比，误差量级）

## 5. 实现要点
（代码位置、坑、参数选择）

## 6. 结论与疑问
（我确认了什么，还有什么没搞懂）

## 参考
- 教材：...
- 论文：...
- 代码：...
```

### 代码规范

- **注释解释「为什么」，不解释「是什么」**：写清假设、数值条件、公式来源。
- 每个可运行脚本必须有 `main()` 入口 + 固定随机种子 + 结果保存到 `plots/`。
- 关键公式旁标注教材/论文出处，方便回溯。
- 提交前跑 `pre-commit`（格式化 + 基础检查）。

### 实验可复现原则

> 任何结论必须能通过 `python experiments/<script>.py` 一键复现。
> 随机性必须显式设定种子；数据落盘而非隐式重算。

---

## 资源清单

### 教材（按优先级）

| 主题 | 首选 | 说明 |
|---|---|---|
| 运动学 / 机器人学 | **《现代机器人学》(Modern Robotics)** — Lynch & Park | 北航 MOOC 有中文字幕，最佳入门 |
| 机器人学基础 | *Robotics, Vision and Control* — Corke | 工具箱同作者，示例丰富 |
| 概率与估计 | **《概率机器人》** — Thrun / Burgard / Fox | SLAM 与状态估计的标准参考 |
| 优化 | **《凸优化》** — Boyd & Vandenberghe | 轨迹优化与 MPC 的数学底座 |
| 最优控制 | *Applied Optimal Control* — Bryson & Ho | 变分法与最优控制推导 |
| 规划 | *Planning Algorithms* — LaValle | 规划算法的体系化梳理 |
| 强化学习 | **《强化学习导论》** — Sutton & Barto | 理论基线，配合实验代码 |

### 课程

- **Coursera · Modern Robotics 专项课程**（Lynch & Park）— 与教材配套，含 MATLAB 作业
- **MIT 6.4212 Robotic Manipulation** — 运动规划 + 操作的最优组合
- **MIT Underactuated Robotics**（Russ Tedrake）— 动态与控制的深度专题
- **ETH Zürich · Autonomous Mobile Robots** — 移动机器人全栈
- **中国大学 MOOC · 北航《机器人学》** — 中文体系化补充

### 常用开源库（读源码优先级）

| 领域 | 项目 |
|---|---|
| 运动规划 | OMPL、MoveIt 2 |
| 移动导航 | Nav2 |
| 状态估计 / SLAM | g2o、GTSAM、ORB-SLAM3、FAST-LIO2、LIO-SAM、VINS-Fusion |
| 刚体动力学 | Pinocchio、RBDyn、Drake |
| 控制 | ros2_control、Control-Algorithms |
| 强化学习 | Stable-Baselines3、Isaac Lab、MuJoCo |

> **源码阅读原则**：先跑通官方 demo，再读核心类，**最后**才通读全文；每读完一个模块写一段「它的抽象为什么这样设计」。

---

## 里程碑与验收

| 里程碑 | 内容 | 验收标准 | 状态 |
|---|---|---|---|
| **M1** | 数学与李群基础 | 自研旋转运算库通过数值微分与 Kabsch 对拍 | ⬜ |
| **M2** | 6-DOF 机械臂运动学 | 正逆解 + 雅可比自检通过，工作空间可视化 | ⬜ |
| **M3** | 刚体动力学库 | RNEA 与 Lagrangian 实现误差 < 1e-6 | ⬜ |
| **M4** | 稳定控制器 | 倒立摆 + 机械臂力矩控制稳定，含 Lyapunov 证明 | ⬜ |
| **M5** | 运动规划框架 | A*/RRT*/CHOMP 可视化 + 收敛性实验 | ⬜ |
| **M6** | 状态估计 | EKF/UKF/PF 三者横向对比报告 | ⬜ |
| **M7** | 学习算法基线 | PPO/SAC 在标准基准上复现基准曲线 | ⬜ |
| **M8** | 端到端系统 | ROS 2 仿真环境完成一次可复现任务并录制回放 | ⬜ |

> 里程碑完成时在 `reviews/` 留一份 **复盘文档**：做了什么、哪里卡住了、下一步怎么调整。

---

## 每周节奏

| 时间 | 事项 | 时长 |
|---|---|---|
| 周一 | 确定本周目标（对应一个 M 里程碑子任务） | 0.5 h |
| 周二 – 周四 | 理论阅读 + 公式手推 + 最小代码验证 | 1.5 h/天 |
| 周五 | 实验脚本成型 + 图表产出 + 结论撰写 | 2 h |
| 周六 | 复盘：更新笔记、标注未解问题、提交代码 | 1 h |
| 周日 | 休息，或选做「延伸阅读」 | — |

> **反模式**：只读不写、只抄不推、只跑不看图、只堆代码不写结论。

---

## 参与方式

- **新增笔记**：放入对应 `notes/NN_xxx/` 目录，遵循笔记模板。
- **新增算法**：在 `src/<主题>/` 下实现，附最小可运行示例与数值验证。
- **提交信息**：遵循 `type(scope): subject`，例如 `feat(kinematics): add numerical jacobian check`
- **PR 要求**：说明「改了什么 / 为什么 / 如何验证」，附实验输出图。

---

## 当前状态

| 阶段 | 状态 |
|---|---|
| 阶段 0 · 数学与工具链 | 🔲 未开始 |
| 阶段 1 · 运动学 | 🔲 未开始 |
| 阶段 2 · 动力学 | 🔲 未开始 |
| 阶段 3 · 控制 | 🔲 未开始 |
| 阶段 4 · 运动规划 | 🔲 未开始 |
| 阶段 5 · 感知与状态估计 | 🔲 未开始 |
| 阶段 6 · 学习方法 | 🔲 未开始 |
| 阶段 7 · 系统集成 | 🔲 未开始 |

---

<div align="center">

**「先想清楚，再写代码；先跑出图，再下结论。」**

</div>
