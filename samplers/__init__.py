"""Samplers 子模块."""

from .base import BaseSampler
from .ddpm import DDPMSampler
from .ddim import DDIMSampler
from .dpm_solver import DPMSolver2Sampler
from .euler import EulerSampler

__all__ = [
    'BaseSampler',
    'DDPMSampler',
    'DDIMSampler',
    'DPMSolver2Sampler',
    'EulerSampler',
]


def get_sampler(name: str, model, schedule, device='cuda', **kwargs):
    """工厂函数：按名字创建 sampler."""
    name = name.lower()
    if name == 'ddpm':
        return DDPMSampler(model, schedule, device)
    elif name == 'ddim':
        eta = kwargs.get('eta', 0.0)
        return DDIMSampler(model, schedule, device, eta=eta)
    elif name == 'dpm-solver' or name == 'dpm_solver':
        return DPMSolver2Sampler(model, schedule, device)
    elif name == 'euler':
        return EulerSampler(model, schedule, device, ancestral=False)
    elif name == 'euler-a' or name == 'eulera':
        return EulerSampler(model, schedule, device, ancestral=True)
    else:
        raise ValueError(f"Unknown sampler: {name}")
