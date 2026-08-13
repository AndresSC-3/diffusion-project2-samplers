"""
DPM-Solver-2 Sampler

实现 DPM-Solver (Lu et al. NeurIPS 2022) 的二阶版本。

核心思想：把 probability flow ODE 改写为
    dx/dλ = g(λ) · ε_θ(...)
其中 λ = log(α/σ)（log-SNR/2）。

在 λ 空间做高阶 Runge-Kutta 离散化，得到比 DDIM 精确得多的 sampler。

参考：L07 讲义 §5, Lu 2022 论文 §3 算法 1 / 2.

注意：本实现采用 "discrete DPM-Solver" 形式，与 diffusers 中 DPMSolverMultistepScheduler
对应。完整理论请参考论文。
"""

import torch
from .base import BaseSampler, linear_timesteps


class DPMSolver2Sampler(BaseSampler):
    """
    DPM-Solver-2 (singlestep / midpoint version).

    每步计算：
        1. 在 t 评估 ε_θ
        2. 走中点 t_mid，再评估 ε_θ
        3. 用两次 ε_θ 平均更新到 t_prev

    每步 NFE = 2（vs DDIM 的 NFE = 1）。
    """

    def __init__(self, model, schedule, device='cuda'):
        super().__init__(model, schedule, device)
        # 预计算 λ_t = log(α_t / σ_t)
        # α_t = sqrt(α̅_t), σ_t = sqrt(1 - α̅_t)
        with torch.no_grad():
            alpha_t = torch.sqrt(schedule.alphas_cumprod)
            sigma_t = torch.sqrt(1 - schedule.alphas_cumprod)
            self.lambdas = torch.log(alpha_t / sigma_t)
            self.alpha_t = alpha_t
            self.sigma_t = sigma_t

    def get_timesteps(self, num_steps: int):
        """
        DPM-Solver 推荐用 λ-均匀的时间步。
        简化版：用 linear。
        """
        return linear_timesteps(num_steps, self.T)

    @torch.no_grad()
    def sample(self, shape, num_steps: int, return_trajectory=False):
        """
        覆盖父类 sample，因为 DPM-Solver-2 每步需要两次 model call。
        """
        x = torch.randn(shape, device=self.device)
        timesteps = self.get_timesteps(num_steps)
        trajectory = [x.clone()] if return_trajectory else None

        self.model.eval()
        for i in range(len(timesteps)):
            t = timesteps[i]
            t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else -1

            x = self._dpm_solver_2_step(x, t, t_prev)

            if return_trajectory:
                trajectory.append(x.clone())

        return (x, trajectory) if return_trajectory else x

    @torch.no_grad()
    def _dpm_solver_2_step(self, x_t, t, t_prev):
        """
        DPM-Solver-2 (singlestep, midpoint).

        ========================================
        TODO 11: 计算中点时间步与 λ
        ========================================
        提示：
        - λ_t = log(α̅_t)/2 - log(1-α̅_t)/2  (已经预计算在 self.lambdas[t])
        - 中点 λ_mid = (λ_t + λ_{t-1}) / 2
        - 找到最接近 λ_mid 的离散时间步作为 t_mid
        """
        t_tensor = torch.full((x_t.shape[0],), t, device=self.device, dtype=torch.long)

        # 处理最后一步：t_prev = -1 时退化为 DDIM 一步
        if t_prev < 0:
            eps = self.model(x_t, t_tensor)
            x_hat_0 = (x_t - self.sigma_t[t] * eps) / self.alpha_t[t]
            return x_hat_0.clamp(-1, 1)

        # ─────────────── TODO 11 ───────────────
        # 1. lambda_t = self.lambdas[t]
        # 2. lambda_prev = self.lambdas[t_prev]
        # 3. lambda_mid = (lambda_t + lambda_prev) / 2
        # 4. t_mid: 找到 self.lambdas 中最接近 lambda_mid 的索引
        #    用 torch.argmin((self.lambdas - lambda_mid).abs()).item()
        # 5. h = lambda_prev - lambda_t  (这是步长，会用在 TODO 12)
        raise NotImplementedError("TODO 11: 计算 t_mid 和步长 h")
        # ──────────────────────────────────────

        # ─────────────── TODO 12 ───────────────
        # 实现 DPM-Solver-2 (midpoint method)
        #
        # Step 1: 在 t 评估 ε
        # eps_t = self.model(x_t, t_tensor)
        #
        # Step 2: 用一阶（DDIM-like）走半步到 t_mid
        # 这里用 simplified form:
        #   x_mid = (alpha_mid / alpha_t) * x_t - sigma_mid * (exp(h/2) - 1) * eps_t
        #
        # Step 3: 在 t_mid 评估 ε
        # t_mid_tensor = torch.full(...)
        # eps_mid = self.model(x_mid, t_mid_tensor)
        #
        # Step 4: 用 mid-point 法走完整步到 t_prev
        #   x_prev = (alpha_prev / alpha_t) * x_t - sigma_prev * (exp(h) - 1) * eps_mid
        #
        # 注意：以上公式是参考形式，具体常数请对照 Lu 2022 论文 §3 公式 (3.7)-(3.8)
        # 不同实现版本（exponential integrator vs 直接形式）会有细微差别
        # ──────────────────────────────────────
        raise NotImplementedError("TODO 12: 实现 DPM-Solver-2 midpoint 更新")

    def step(self, x_t, eps_pred, t, t_prev):
        """因为 DPM-Solver-2 在 sample 里直接处理，这个方法不用."""
        raise NotImplementedError("DPM-Solver-2 uses custom sample(); step() not used")

    @property
    def name(self):
        return "DPM-Solver-2"


if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from project1_path import add_project1_to_path
    add_project1_to_path()
    from schedule import DDPMSchedule

    class DummyModel(torch.nn.Module):
        def forward(self, x, t):
            return torch.zeros_like(x)

    sched = DDPMSchedule(T=100).to('cpu')
    model = DummyModel().to('cpu')

    try:
        sampler = DPMSolver2Sampler(model, sched, device='cpu')
        x = sampler.sample(shape=(1, 3, 8, 8), num_steps=5)
        print(f"DPM-Solver-2 sampler self-test ✅, x.shape={tuple(x.shape)}")
    except NotImplementedError as e:
        print(f"❌ TODO 未完成: {e}")
