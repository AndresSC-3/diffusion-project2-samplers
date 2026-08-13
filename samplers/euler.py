"""
Euler / Euler Ancestral Sampler（参考实现）

最朴素的 ODE/SDE 离散化。

Euler (确定性)：
    x_{t-Δ} = x_t - dt · ∇log p_t(x_t) · (-g²/2)

Euler Ancestral (Karras 2022)：
    类似 Euler 但加入采样噪声，介于 DDIM 和 DDPM 之间
"""

import torch
from .base import BaseSampler, linear_timesteps


class EulerSampler(BaseSampler):
    """
    Euler discretization of probability flow ODE.

    简化实现：用 EDM 的参数化重写
        σ(t) = √((1-α̅_t)/α̅_t)   (noise level)
        x = √α̅_t · x_clean + √(1-α̅_t) · ε
    """

    def __init__(self, model, schedule, device='cuda', ancestral=False):
        super().__init__(model, schedule, device)
        self.ancestral = ancestral

    def get_timesteps(self, num_steps):
        return linear_timesteps(num_steps, self.T)

    @torch.no_grad()
    def step(self, x_t, eps_pred, t, t_prev):
        s = self.schedule
        a_t = s.alphas_cumprod[t]
        sqrt_a_t = torch.sqrt(a_t)
        sqrt_one_minus_a_t = torch.sqrt(1 - a_t)

        # 估计 x_0
        x_hat_0 = (x_t - sqrt_one_minus_a_t * eps_pred) / sqrt_a_t
        x_hat_0 = x_hat_0.clamp(-1, 1)

        if t_prev < 0:
            return x_hat_0

        a_prev = s.alphas_cumprod[t_prev]
        sqrt_a_prev = torch.sqrt(a_prev)
        sqrt_one_minus_a_prev = torch.sqrt(1 - a_prev)

        if self.ancestral:
            # Euler Ancestral: 加入 sample noise
            # 用 sigma_up = √((1-α̅_{t-1})/(1-α̅_t) · (1-α̅_t/α̅_{t-1}))
            # sigma_down 是确定性部分
            sigma_t = torch.sqrt(1 - a_t)
            sigma_prev = torch.sqrt(1 - a_prev)
            # 简化的 ancestral 形式
            sigma_up = torch.sqrt(sigma_prev**2 - sigma_prev**2 * (a_t / a_prev)).clamp(min=0)
            sigma_down = torch.sqrt(sigma_prev**2 - sigma_up**2).clamp(min=0)

            x_prev = sqrt_a_prev * x_hat_0 + sigma_down * eps_pred
            noise = torch.randn_like(x_t)
            x_prev = x_prev + sigma_up * noise
        else:
            # Pure Euler (确定性，等价于 DDIM eta=0)
            x_prev = sqrt_a_prev * x_hat_0 + sqrt_one_minus_a_prev * eps_pred

        return x_prev

    @property
    def name(self):
        return "EulerA" if self.ancestral else "Euler"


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

    sampler = EulerSampler(model, sched, device='cpu')
    x = sampler.sample(shape=(1, 3, 8, 8), num_steps=10)
    print(f"Euler sampler self-test ✅, x.shape={tuple(x.shape)}")

    sampler_a = EulerSampler(model, sched, device='cpu', ancestral=True)
    x = sampler_a.sample(shape=(1, 3, 8, 8), num_steps=10)
    print(f"EulerA sampler self-test ✅, x.shape={tuple(x.shape)}")
