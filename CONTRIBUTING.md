# 贡献指南

## 提交规范

提交信息遵循 Conventional Commits：

```text
<type>(<scope>): <subject>

<body>   简要说明改动动机与影响
<footer> 关联 issue 或里程碑
```

**type** 取值：`feat` 新功能 / `fix` 修复 / `docs` 文档 / `refactor` 重构 / `test` 测试 / `perf` 性能 / `chore` 工程杂项 / `exp` 实验性（不保证可用）

**scope** 取值：`math` `kinematics` `dynamics` `control` `planning` `estimation` `learning` `system` `docs` `tools`

示例：

```text
feat(kinematics): add numerical jacobian cross-check
docs(notes): complete 01_kinematics DH derivation
exp(planning): rrt_star convergence study
```

## 分支模型

- `main`：始终可运行、笔记完整的主线
- `stage/<NN>-<name>`：单个阶段或单个算法的探索分支
- `fix/<scope>-<issue>`：缺陷修复

## Pull Request 要求

一份合格的 PR 至少包含：

1. **改了什么**：一句话概括
2. **为什么**：动机或对应的问题
3. **如何验证**：可复现命令 + 结果图（存入 `plots/`）
4. **影响范围**：是否影响既有笔记结论或代码接口

## 质量门槛

提交前请确保：

```bash
pip install pre-commit && pre-commit install   # 首次配置
pre-commit run --all-files                     # 全量检查
pytest -q                                     # 单元测试
```

- Python 代码必须通过 `ruff` 检查与格式化
- 涉及数值结果的改动，必须附数值对拍（参考实现 / 数值微分 / 文献值）
- 笔记中的每个核心公式，需在代码中有对应实现或可复现实验

## 目录归属规则

| 内容类型 | 放置位置 |
|---|---|
| 理论推导、手推笔记 | `notes/NN_xxx/` |
| 算法实现（可复用模块） | `src/<scope>/` |
| 可运行的验证/研究脚本 | `experiments/` |
| 生成图表 | `plots/`（自动生成，不手改） |
| 长期沉淀（术语表、速查、踩坑） | `docs/` |
| 环境配置与辅助脚本 | `tools/` |
| ROS 2 节点与配置 | `ros2_ws/src/` |

## 证据强度标注约定

所有笔记结论必须标注证据强度，四档定义：

| 档位 | 判定标准 |
|---|---|
| **充分** | ≥2 个独立来源交叉验证 + 数值实验对拍通过 |
| **较强** | 单一定权威来源支持 + 自己的数值验证通过 |
| **有限** | 单一来源，或仅有逻辑自洽但无实验验证 |
| **不足** | 直觉推测 / 未验证的假设，必须在文中显式标注为待验证 |

> 禁止把「不足」级结论写成确定陈述。
