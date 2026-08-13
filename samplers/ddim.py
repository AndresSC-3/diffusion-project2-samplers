"""
DDIM Sampler

实现 DDIM (Song et al. ICLR 2021)。

DDIM 反向公式：
    x_{t-1} = √α̅_{t-1} · x̂_0(x_t) + √(1-α̅_{t-1}-σ_t²) · ε_θ(x_t, t) + σ_t · z

其中 x̂_0(x_t) = (x_t - √(1-α̅_t) · ε_θ) / √α̅_t

当 σ_t = 0 时确定性（DDIM 默认）；σ_t² = β̃_t 时退化为 DDPM。

参考：L07 讲义 §3, derive_05_ddim.md
"""

import torch
from .base import BaseSampler, linear_timesteps, quadratic_timesteps


class DDIMSampler(BaseSampler):
    """
    DDIM Sampler.

    Args:
        model, schedule, device: 同 BaseSampler
        eta: 插值系数 ∈ [0, 1]
            - eta=0: 确定性 DDIM（默认）
            - eta=1: 等价 DDPM（但可跳步）
        timestep_strategy: 'linear' or 'quadratic'
    """

    def __init__(self, model, schedule, device='cuda', eta=0.0,
                 timestep_strategy='linear'):
        super().__init__(model, schedule, device)
        self.eta = eta
        self.timestep_strategy = timestep_strategy

    def get_timesteps(self, num_steps: int):
        if self.timestep_strategy == 'linear':
            return linear_timesteps(num_steps, self.T)
        elif self.timestep_strategy == 'quadratic':
            return quadratic_timesteps(num_steps, self.T)
        else:
            raise ValueError(f"Unknown strategy: {self.timestep_strategy}")

    @torch.no_grad()
    def step(self, x_t, eps_pred, t, t_prev):
        """
        DDIM 单步更新。

        ========================================
        TODO 9: 实现 x̂_0 估计
        ========================================
        提示：
        - x̂_0 = (x_t - √(1-α̅_t) · ε) / √α̅_t
        - 从 self.schedule 取 alphas_cumprod[t]
        - 注意数值稳定（避免 α̅_t 接近 0 时直接除）
        - 建议把 x̂_0 clip 到 [-1, 1]（如果训练数据归一化到 [-1, 1]）

        ========================================
        TODO 10: 实现 DDIM 更新
        ========================================
        提示：
        - 需要 α̅_{t_prev}；当 t_prev = -1 时，α̅_{t_prev} 定义为 1.0
        - σ_t² = η² · β̃_t = η² · (1-α̅_{t-1})/(1-α̅_t) · β_t
        - 更新公式：
            dir_xt = √(1-α̅_{t-1}-σ_t²) · ε_θ
            x_{t-1} = √α̅_{t-1} · x̂_0 + dir_xt + σ_t · z   (z ~ N(0, I) if eta > 0)
        - 当 t_prev = -1 时返回 x̂_0（最后一步直接给重构）
        """
        s = self.schedule
        alpha_bar_t = s.alphas_cumprod[t]

        # ─────────────── TODO 9 ───────────────
        # 计算 x̂_0
        # x_hat_0 = ...
        # 提示：用 torch.sqrt(alpha_bar_t) 和 torch.sqrt(1 - alpha_bar_t)
        # 建议加上 clip：x_hat_0 = x_hat_0.clamp(-1, 1)
        raise NotImplementedError("TODO 9: 实现 x̂_0 估计")
        # ─────────────────────────────────────

        # 处理边界 t_prev = -1（最后一步）
        if t_prev < 0:
            return x_hat_0

        alpha_bar_t_prev = s.alphas_cumprod[t_prev]

        # ─────────────── TODO 10 ───────────────
        # 1. 计算 σ_t（根据 eta）
        #    β_tilde = (1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_t_prev_safe)
        #    或更简单的形式：σ²_t = η² · (1 - α̅_{t-1})/(1-α̅_t) · (1 - α̅_t/α̅_{t-1})
        # sigma_t = ...

        # 2. 计算方向项 dir_xt
        # dir_xt = ...
        # 提示：dir_xt = sqrt(1 - alpha_bar_t_prev - sigma_t^2) * eps_pred
        # 注意：当 sigma_t = 0 时，dir_xt = sqrt(1 - alpha_bar_t_prev) * eps_pred

        # 3. 计算 x_{t-1}
        # noise = torch.randn_like(x_t) if self.eta > 0 else 0
        # x_prev = sqrt(alpha_bar_t_prev) * x_hat_0 + dir_xt + sigma_t * noise

        # return x_prev
        raise NotImplementedError("TODO 10: 实现 DDIM 更新公式")
        # ──────────────────────────────────────

    @property
    def name(self):
        return f"DDIM(eta={self.eta})"


# ─────────── self-test ───────────
if __name__ == '__main__':
    """
    简单 self-test：检查 DDIM 在玩具 schedule 上能跑通。
    实际效果检测请用 benchmark.py。
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from project1_path import add_project1_to_path
    add_project1_to_path()
    from schedule import DDPMSchedule

    class DummyModel(torch.nn.Module):
        """假的 noise predictor，输出全 0"""
        def forward(self, x, t):
            return torch.zeros_like(x)

    sched = DDPMSchedule(T=100, beta_schedule='linear').to('cpu')
    model = DummyModel().to('cpu')

    try:
        sampler = DDIMSampler(model, sched, device='cpu', eta=0.0)
        # 这会触发 NotImplementedError 如果 TODO 没填
        x = sampler.sample(shape=(2, 3, 8, 8), num_steps=10)
        print(f"DDIM sampler self-test ✅, x.shape={tuple(x.shape)}")
    except NotImplementedError as e:
        print(f"❌ TODO 未完成: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
