# Project 2: 采样器对比 (DDIM / DPM-Solver / Euler)

> **难度**：中
> **预期完成时间**：1 周（含实验时间）
> **前置**：完成 Project 1，至少有一个训好的 DDPM checkpoint

## 配套教材

讲义、公式推导、论文导读在教材库，开始前请确认已 clone：

```bash
git clone https://github.com/Qi-StarterTrain/diffusion-models-starter-materials.git
```

本项目用到：`slides/L07_ddim_fast_sampling.md`、`derivations/derive_05_ddim.md`，
以及 `paper_notes/` 下的 `04_DDIM_Song2020.md`、`08_DPMSolver_Lu2022.md`。

---

## 任务概述

复用 Project 1 训好的 DDPM 模型，**不重新训练**，实现并对比多种 sampler。

学习目标：
1. 理解 sampler 与训练目标解耦的核心思想
2. 实现 DDIM、DPM-Solver、Euler 等主流 sampler
3. 在 CIFAR-10 上做严格的 FID-NFE Pareto 评估
4. 体会"工程上 sampler 选择"的重要性

---

## 目录结构

```
（仓库根目录）
├── README.md                    ← 本文件
├── samplers/
│   ├── __init__.py
│   ├── base.py                  ← 抽象基类（已提供）
│   ├── ddpm.py                  ← 参考实现（已提供）
│   ├── ddim.py                  ← TODO 9-10：你来实现
│   ├── dpm_solver.py            ← TODO 11-12：你来实现
│   └── euler.py                 ← 参考实现（已提供）
├── benchmark.py                 ← FID-NFE 评估脚本（已提供）
├── visualize_trajectories.py    ← 轨迹可视化（已提供）
├── project1_path.py             ← 定位 Project 1 代码（已提供，见下方"数据流约定"）
├── experiment_log_template.md   ← 实验日志模板
└── configs/
    ├── ddim.yaml
    ├── dpm_solver.yaml
    └── euler.yaml
```

---

## 任务清单

### 任务 A（必做）：实现 DDIM

完成 `samplers/ddim.py` 中的 **TODO 9, 10**。

参考：
- L07 讲义 §3
- 推导手稿 derive_05

跑 self-test（在仓库根目录执行）：

```bash
python -m samplers.ddim
```

测试用例：在 MNIST 上跑通 50 步采样，得到清晰数字。

---

### 任务 B（必做）：FID-NFE 评估

运行 `benchmark.py`，对 DDIM 在 CIFAR-10 上做以下扫描：
- NFE = [10, 20, 50, 100, 250]
- 每个 NFE 计算 FID (5000 samples)

```bash
python benchmark.py \
    --ckpt ../diffusion-project1-ddpm/runs/exp_cifar10/ckpt/final.pt \
    --sampler ddim --steps 10 20 50 100 250 \
    --num_samples 5000 --output runs/benchmark_ddim.json
```

提交 Pareto 曲线（FID vs NFE）+ 简短分析。

---

### 任务 C（必做）：轨迹对比

运行 `visualize_trajectories.py`，对比 DDIM 和 DDPM 的采样轨迹：
- 固定相同 $x_T$
- 可视化中间 $x_t$（每隔 10 步）
- 对比两者在像素空间的"行走路径"

```bash
python visualize_trajectories.py \
    --ckpt ../diffusion-project1-ddpm/runs/exp_cifar10/ckpt/final.pt \
    --samplers ddpm ddim --steps 50 \
    --output runs/trajectory_compare.png
```

提交可视化图 + 1-2 段观察。

---

### 任务 D（进阶）：实现 DPM-Solver-2

完成 `samplers/dpm_solver.py` 中的 **TODO 11, 12**。

参考：Lu 2022 论文 §3 算法 1 / 2。

测试：在相同 NFE 下，DPM-Solver-2 应当 FID 低于 DDIM。

---

### 任务 E（挑战）：DDIM Inversion

实现 `samplers/ddim_inversion.py`：
1. 给定真实图像 $x_0$
2. 用 DDIM 反向公式 inversion 得到 $\hat x_T$
3. 用 DDIM 正向采样 $\hat x_T$ 得到 $\hat x_0$
4. 测量 $\| x_0 - \hat x_0 \|$（重构误差）

不同步数下 inversion 质量？

---

## 评分细则

| 项 | 权重 | 评分要点 |
|----|------|---------|
| 任务 A（DDIM） | 30% | 代码正确性、self-test 通过、生成质量 |
| 任务 B（评估） | 25% | Pareto 曲线 + 分析合理性 |
| 任务 C（轨迹） | 15% | 可视化清晰，观察有 insight |
| 任务 D（DPM-Solver） | 20% | 进阶任务 |
| 任务 E（Inversion） | 10% | 挑战任务（可选） |

---

## 数据流约定

本项目**不重新训练**，直接复用 Project 1 的 `schedule.py`、`model/`、`dataset.py`
和训好的 checkpoint。推荐把两个仓库 clone 到同一层目录：

```
parent/
├── diffusion-ddpm-<你的用户名>/       ← 你的 Project 1 作业仓库
│   └── runs/exp_cifar10/ckpt/final.pt
└── diffusion-samplers-<你的用户名>/   ← 本仓库（实际名字以 Classroom 生成的为准）
```

`project1_path.py` 会按以下顺序自动定位 Project 1 代码目录：

1. 命令行参数 `--project1_path /abs/path/to/project1`
2. 环境变量 `PROJECT1_PATH`
3. 同级目录 `../diffusion-project1-ddpm`、`../project1_ddpm`、`./project1_ddpm`
4. 同级目录下形如 `diffusion-ddpm-*` / `project1-ddpm-*` 的作业仓库

所以正常情况下什么都不用配就能跑；放在别处时用：

```bash
export PROJECT1_PATH=/abs/path/to/your/project1
# 或
python benchmark.py --project1_path /abs/path/to/your/project1 --ckpt ...
```

自查是否配好：

```bash
python project1_path.py    # 打印找到的 Project 1 目录
```

> ⚠️ Project 1 的 `schedule.py` 里 TODO 未填完时，这里会直接报 `NotImplementedError`。
> 先确保 Project 1 能正常采样，再开始 Project 2。

---

## 环境

在 Project 1 的环境基础上，额外需要：

```bash
pip install torchmetrics[image] matplotlib pyyaml
```

- `benchmark.py` 用 `torchmetrics` 算 FID（首次运行会下载 InceptionV3 权重）
- 本项目**不训练**，显存需求远低于 Project 1；单卡 8GB 足够
- 只有采样和 FID 计算耗时：CIFAR-10 5000 样本一次 FID 评估在 3090 上约 5-15 分钟（视 NFE 而定）

---

## 时间预算（参考）

| 任务 | 编码 | 调试 | 实验 | 报告 |
|------|------|------|------|------|
| A | 2h | 2h | 1h | 0.5h |
| B | 0.5h | 0.5h | 4h (FID 计算慢) | 1h |
| C | 0.5h | 0.5h | 0.5h | 0.5h |
| D | 3h | 2h | 1h | 0.5h |
| E | 2h | 2h | 1h | 0.5h |

总计：约 25h（含实验等待时间）

---

## 提交要求

**截止前将以下内容 push 到你的作业仓库 main 分支**，助教直接在仓库里评分。

```
（仓库根目录）
├── samplers/                       # 含你实现的 TODO 9-12
├── benchmark.py / visualize_trajectories.py
├── runs/
│   ├── benchmark_ddim.json         # 任务 B 的原始结果
│   ├── pareto_fid_nfe.png          # FID-NFE Pareto 曲线
│   └── trajectory_compare.png      # 任务 C 的轨迹对比图
├── samples/                        # 各 sampler 的样本网格图
├── logs/exp_log.md                 # 实验日志（按 experiment_log_template.md）
├── report.md                       # 3-4 页报告
└── debug_log.md                    # 至少 3 条踩坑记录
```

`report.md` 需包含：
1. 任务 A 的 DDIM 公式推导（手写扫描或 LaTeX，1 页）
2. 任务 B 的 Pareto 曲线 + 分析（1-2 页）
3. 任务 C 的轨迹对比图 + 观察（1 页）
4. 任务 D/E（如完成）

> 大文件（checkpoint 等）请用 Git LFS，或者干脆不提交——本项目复用 Project 1 的权重，
> 助教只看采样结果和分析。

---

## 学术诚信

⚠️ `diffusers` 的 `schedulers/` 是很好的参考实现，但：

- 允许参考它的**结构**和参数化方式
- TODO 9-12 必须自己写、自己调
- 直接复制粘贴 `DDIMScheduler` / `DPMSolverMultistepScheduler` 并提交将记 0 分
- 报告里的"踩坑记录"必须真实——抄来的踩坑是看得出来的

---

## 常见 Bug 与解决

### Bug 1: DDIM 采样得到纯噪声

**最常见原因**：
- 时间步方向反了（应当从 T-1 倒到 0）
- $\hat x_0$ 中除以 $\sqrt{\bar\alpha_t}$ 时 $t$ 索引错位

**排查**：
```python
# 第一步采样后打印 x 范围
print(f"after step 1: x.range = [{x.min():.2f}, {x.max():.2f}]")
# 正常应当在 [-2, 2] 范围内
```

### Bug 2: 跳步采样后 FID 异常高

**最常见原因**：时间步选择错误。

确保你的时间步是**严格递减**的整数序列，且最后一步是 0（不是 1）。

```python
# linear sampling for S=50, T=1000
timesteps = list(range(0, 1000, 20))  # [0, 20, 40, ..., 980]
timesteps = timesteps[::-1]            # [980, 960, ..., 0]
```

### Bug 3: DPM-Solver 数值发散

DPM-Solver 在大步长下数值要求更高。建议：
- 用 fp32（不要 fp16）
- 把 $\hat x_0$ clip 到 $[-3, 3]$

---

## 推荐阅读

1. L07 讲义全文
2. DDIM 论文（Song 2021），重点 §3
3. DPM-Solver 论文（Lu 2022），§3 算法部分
4. diffusers 库的 schedulers 源码（参考实现）

---

## 给学生的话

Project 1 让你"造"了 DDPM；Project 2 让你"驾驭"它。

实战中，训练一次模型可以服务多种推理需求（不同步数、不同 sampler、确定/随机）。**理解 training-inference decouple 是工业级扩散模型的核心 know-how**。

DDIM 公式看起来奇怪，但 derive_05 之后你会发现它"显然就该这样"。完成 Project 2 后，再看任何 sampler 论文（DPM++, UniPC, EDM, ...）都能快速定位它的核心 idea。
