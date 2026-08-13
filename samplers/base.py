"""
Sampler 抽象基类

所有具体 sampler 都继承自此类，统一接口。

接口设计原则：
- 接收训好的 noise prediction model 与 schedule
- 提供 `sample` 方法生成图像
- 可选提供 `sample_with_trajectory` 用于可视化
"""

from abc import ABC, abstractmethod
import torch


class BaseSampler(ABC):
    """所有 sampler 的基类."""

    def __init__(self, model, schedule, device='cuda'):
        """
        Args:
            model: 训好的 noise prediction model，
                   forward signature: model(x_t, t) -> eps_pred
            schedule: Project 1 的 DDPMSchedule 实例。本模块用到的 buffer 名：
                      T, betas, alphas, alphas_cumprod, alphas_cumprod_prev,
                      sqrt_alpha_bar, sqrt_one_minus_alpha_bar, posterior_variance
            device: 计算设备
        """
        self.model = model
        self.schedule = schedule
        self.device = device
        self.T = schedule.T

    @abstractmethod
    def get_timesteps(self, num_steps: int):
        """
        生成时间步子序列（从 T-1 倒序到 0）。

        Args:
            num_steps: 想用的步数

        Returns:
            list[int] of length num_steps, 严格递减
        """
        pass

    @abstractmethod
    def step(self, x_t: torch.Tensor, eps_pred: torch.Tensor,
             t: int, t_prev: int) -> torch.Tensor:
        """
        从 x_t 单步更新到 x_{t_prev}。

        Args:
            x_t: 当前状态 (B, C, H, W)
            eps_pred: 网络预测的噪声 (B, C, H, W)
            t: 当前时间步（int）
            t_prev: 下一个时间步（int，< t）

        Returns:
            x_{t_prev}: 更新后的状态
        """
        pass

    @torch.no_grad()
    def sample(self, shape, num_steps: int, return_trajectory=False):
        """
        采样接口。

        Args:
            shape: 输出 tensor 形状，如 (B, 3, 32, 32)
            num_steps: 采样步数
            return_trajectory: 是否返回中间 x_t

        Returns:
            x_0: 最终生成结果
            (optional) trajectory: list of intermediate x_t
        """
        # 初始化纯噪声
        x = torch.randn(shape, device=self.device)

        # 获取时间步序列
        timesteps = self.get_timesteps(num_steps)
        # 在末尾加 -1，方便迭代
        timesteps_extended = list(timesteps) + [-1]

        trajectory = [x.clone()] if return_trajectory else None

        self.model.eval()
        for i in range(len(timesteps)):
            t = timesteps_extended[i]
            t_prev = timesteps_extended[i + 1]

            t_tensor = torch.full((shape[0],), t, device=self.device, dtype=torch.long)
            eps_pred = self.model(x, t_tensor)

            x = self.step(x, eps_pred, t, t_prev)

            if return_trajectory:
                trajectory.append(x.clone())

        if return_trajectory:
            return x, trajectory
        return x

    @property
    def name(self) -> str:
        """Sampler 名称（用于 logging）."""
        return self.__class__.__name__


# ─────────── 通用工具函数 ───────────

def extract_schedule_values(schedule, t: int):
    """
    从 schedule 中提取时间步 t 的相关值（标量形式）。

    注意：属性名与 Project 1 的 `DDPMSchedule` 保持一致
    （`sqrt_alpha_bar` / `sqrt_one_minus_alpha_bar`，不是 diffusers 的
     `sqrt_alphas_cumprod` 写法）。

    Returns:
        dict with keys: 'beta', 'alpha', 'alpha_bar', ...
    """
    return {
        'beta': schedule.betas[t].item(),
        'alpha': schedule.alphas[t].item(),
        'alpha_bar': schedule.alphas_cumprod[t].item(),
        'sqrt_alpha_bar': schedule.sqrt_alpha_bar[t].item(),
        'sqrt_one_minus_alpha_bar': schedule.sqrt_one_minus_alpha_bar[t].item(),
        'posterior_variance': schedule.posterior_variance[t].item(),
    }


def linear_timesteps(num_steps: int, T: int):
    """均匀间隔时间步."""
    step = T // num_steps
    return list(range(T - 1, -1, -step))[:num_steps]


def quadratic_timesteps(num_steps: int, T: int):
    """前期密集的时间步."""
    seq = (torch.linspace(0, (T - 1) ** 0.5, num_steps) ** 2).long()
    return list(reversed(seq.tolist()))
