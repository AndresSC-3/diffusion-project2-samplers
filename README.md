# Project 2: 采样器对比 (DDIM / DPM-Solver / Euler)

> **难度**：中
> **预期完成时间**：1 周（含实验时间）
> **前置**：完成 Project 1，至少有一个训好的 DDPM checkpoint

## 配套教材

讲义、公式推导、论文导读在教材库，开始前请确认已 clone：

```bash
git clone https://github.com/Qi-StarterTrain/diffusion-models-starter-materials.git
```

本项目用到：

| 教材库文件 | 用途 |
|-----------|------|
| `slides/L07_ddim_fast_sampling.md` | 主线讲义。§3 = DDIM 更新公式（任务 A）、§5 = DPM-Solver（任务 D）、§8 = 工程要点、§9 = Inversion（任务 E） |
| `derivations/derive_05_ddim.md` | 非马尔可夫完整推导。§2.3 后验公式、§3 与 DDPM 的关系、§5.1 跳步公式 |
| `notebooks/nb05_ddim_vs_ddpm.ipynb` | 2D 玩具版的 DDIM vs DDPM 对比——先在这里跑通再上 CIFAR-10 会省很多调试时间 |
| `paper_notes/04_DDIM_Song2020.md` | DDIM 论文导读 |
| `paper_notes/08_DPMSolver_Lu2022.md` | DPM-Solver 论文导读 |
| `supplementary/ode-sde-numerical-methods.md` | 卡在"为什么高阶求解器更准"时看 |

> L07 §11 的课后任务里写的 `ddim_sampler.py`，就是本仓库的 `samplers/ddim.py`；
> 讲义按"单文件"描述，本仓库按 `BaseSampler` 接口拆成了 `samplers/` 包。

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
├── check_compat.py              ← 兼容性自检（已提供，动手前先跑一遍）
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
    --ckpt ../diffusion-project1-ddpm/runs/exp_cifar10_baseline/ckpt/final.pt \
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
    --ckpt ../diffusion-project1-ddpm/runs/exp_cifar10_baseline/ckpt/final.pt \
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

## 自查问题（在报告中回答前 4 道）

前 3 道来自 L07 §11 课后思考题，第 4-5 道来自 derive_05 §10：

1. **确定性**：DDIM 为什么是"确定性"的？给定相同 $x_T$，输出是否一定相同？
   （提示：先想清楚 `eta=0` 时公式里还有没有 `randn`，再想 GPU 上的非确定性算子）
2. **时间步**：如果用 DDIM 100 步推理一个**用 cosine schedule 训练**的模型，
   时间步该怎么选？和 linear schedule 下的选法一样吗？为什么？
3. **插值**：为什么 $\sigma_t$ 在 DDIM（$\eta=0$）和 DDPM（$\eta=1$）之间插值，
   会得到不同的生成质量？小步数下哪一端更好，为什么？
4. **退化**：证明 $\sigma_t^2 = \tilde\beta_t$ 时 DDIM 更新式退化为 DDPM 的 $\tilde\mu_t$。
5. **误差来源**（做了任务 E 再答）：DDIM Inversion 的重构误差来自哪里？
   为什么步数越多误差不一定越小？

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
│   └── runs/exp_cifar10_baseline/ckpt/final.pt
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

**动手写 TODO 之前，先跑一遍兼容性自检**：

```bash
python check_compat.py
```

它会依次确认：能否找到 Project 1、Project 1 的 `schedule.py` 是否已实现、
`DDPMSchedule` 是否提供本仓库用到的全部 buffer、参考实现（DDPM / Euler）能否跑通。
DDIM / DPM-Solver 显示 `⏳ TODO 未完成` 是预期的——那正是你要写的部分。

> ⚠️ Project 1 的 `schedule.py` 里 TODO 未填完时会直接报 `NotImplementedError`。
> 先确保 Project 1 能正常采样，再开始 Project 2。
>
> ⚠️ 本仓库沿用 Project 1 的 buffer 命名：`sqrt_alpha_bar` / `sqrt_one_minus_alpha_bar`，
> **不是** `diffusers` 风格的 `sqrt_alphas_cumprod`。抄 diffusers 代码时注意换名，
> 否则会报 `AttributeError`。改过 Project 1 的 `schedule.py` 时 `check_compat.py` 会告诉你缺哪个。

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
4. 上面"自查问题"的前 4 道
5. 任务 D/E（如完成）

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

确保你的时间步是**严格递减**的整数序列。本仓库的约定（见 `base.py`）是：

- `get_timesteps(S)` 返回 $S$ 个递减时间步，例如 `linear_timesteps(50, 1000)` → `[999, 979, ..., 19]`
- `BaseSampler.sample` 在末尾补一个 **`t_prev = -1`** 的哨兵，`step()` 收到 `t_prev < 0`
  时直接返回 $\hat x_0$——最后一步的"落地"由这里完成，所以序列本身**不需要**以 0 结尾

如果你自己写 `get_timesteps`，只要保证严格递减、长度为 $S$ 即可；
真正容易错的是把序列写成递增，或者忘了 `t_prev < 0` 的分支。

### Bug 3: DPM-Solver 数值发散

DPM-Solver 在大步长下数值要求更高。建议：
- 用 fp32（不要 fp16）
- 把 $\hat x_0$ clip 一下再往下算

> **关于 clip 范围**：本仓库的参考实现（`euler.py`、`dpm_solver.py`）统一用 $[-1, 1]$，
> 与训练数据的归一化范围一致，建议你的 DDIM 也保持一致。
> L07 §8.1 给的是更宽松的 $[-3, 3]$——两者都能用，$[-1,1]$ 在小步数下通常 FID 略好，
> 但**别在同一次 Pareto 对比里混用两种设置**，否则曲线不可比。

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
