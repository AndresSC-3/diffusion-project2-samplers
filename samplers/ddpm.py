"""
DDPM Ancestral Sampler（参考实现，完整）

这是 Project 1 中 p_sample_loop 的"包装版"，符合 BaseSampler 接口。

不需要修改，作为对比基准。
"""

import torch
from .base import BaseSampler


class DDPMSampler(BaseSampler):
    """DDPM 标准 ancestral sampling."""

    def get_timesteps(self, num_steps: int):
        """
        DDPM 必须用全部 T 步。
        如果传入 num_steps != T，发出警告。
        """
        if num_steps != self.T:
            print(f"[警告] DDPM ancestral sampling 应该用全部 {self.T} 步，"
                  f"传入 num_steps={num_steps} 会被忽略，使用 T={self.T}")
        return list(range(self.T - 1, -1, -1))

    @torch.no_grad()
    def step(self, x_t, eps_pred, t, t_prev):
        """
        DDPM 单步更新：
        μ = (1/√α_t)(x_t - β_t/√(1-α̅_t) · ε)
        x_{t-1} = μ + √β̃_t · z   (t > 0)
                = μ                (t = 0)
        """
        s = self.schedule
        beta_t = s.betas[t]
        alpha_t = s.alphas[t]
        sqrt_one_minus_alpha_bar = s.sqrt_one_minus_alphas_cumprod[t]

        # 均值
        mean = (x_t - beta_t / sqrt_one_minus_alpha_bar * eps_pred) / torch.sqrt(alpha_t)

        if t > 0:
            # posterior variance β̃_t
            alpha_bar_prev = s.alphas_cumprod[t - 1] if t > 0 else torch.tensor(1.0)
            var = beta_t * (1 - alpha_bar_prev) / (1 - s.alphas_cumprod[t])
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(var) * noise
        else:
            return mean

    @property
    def name(self):
        return "DDPM"


if __name__ == '__main__':
    # Smoke test - 不需要真实模型，只检查接口
    print("DDPMSampler module loaded successfully ✅")
    print(f"  class: {DDPMSampler.__name__}")
    print(f"  base: {DDPMSampler.__bases__[0].__name__}")
