"""
兼容性自检：确认本仓库能正确对接 Project 1 的代码。

在动手写 TODO 之前先跑一遍：

    python check_compat.py

它会检查：
1. 能否找到 Project 1 目录（project1_path.py）
2. Project 1 的 schedule.py 是否已实现（TODO 1 填了没）
3. DDPMSchedule 是否提供本仓库用到的全部 buffer
4. 参考实现 DDPM / Euler sampler 能否在玩具尺寸上跑通

TODO 9-12 还没填时，DDIM / DPM-Solver 会报 NotImplementedError，这是预期行为。
"""

import sys

import torch

from project1_path import add_project1_to_path

# 本仓库 samplers/ 会用到的 schedule buffer
REQUIRED_BUFFERS = [
    'betas', 'alphas', 'alphas_cumprod', 'alphas_cumprod_prev',
    'sqrt_alpha_bar', 'sqrt_one_minus_alpha_bar', 'posterior_variance',
]


class DummyModel(torch.nn.Module):
    """假的 noise predictor，输出全 0——只用来验证接口，不看生成质量."""

    def forward(self, x, t):
        return torch.zeros_like(x)


def main():
    ok = True

    # ── 1. 定位 Project 1 ──
    try:
        p1 = add_project1_to_path()
        print(f"✅ [1/4] 找到 Project 1：{p1}")
    except FileNotFoundError as e:
        print(f"❌ [1/4] {e}")
        return 1

    # ── 2. schedule.py 是否已实现 ──
    from schedule import DDPMSchedule
    try:
        sched = DDPMSchedule(T=100, beta_schedule='linear').to('cpu')
        print("✅ [2/4] Project 1 的 schedule.py 可用")
    except NotImplementedError:
        print("❌ [2/4] Project 1 的 schedule.py 还有 TODO 没填（linear_beta_schedule）。\n"
              "        先把 Project 1 做完，再开始 Project 2。")
        return 1

    # ── 3. buffer 名是否齐全 ──
    missing = [name for name in REQUIRED_BUFFERS if not hasattr(sched, name)]
    if missing:
        ok = False
        print(f"❌ [3/4] DDPMSchedule 缺少这些 buffer：{', '.join(missing)}\n"
              f"        本仓库沿用 Project 1 的命名（sqrt_alpha_bar 而非 sqrt_alphas_cumprod）。\n"
              f"        如果你改过 Project 1 的 schedule.py，请同步改 samplers/ 里的取值。")
    else:
        print(f"✅ [3/4] schedule buffer 齐全（{len(REQUIRED_BUFFERS)} 个）")

    # ── 4. 参考实现能否跑通 ──
    from samplers import get_sampler

    model = DummyModel().to('cpu')
    shape = (2, 3, 8, 8)

    for name, num_steps in [('ddpm', 100), ('euler', 10), ('ddim', 10), ('dpm-solver', 5)]:
        sampler = get_sampler(name, model, sched, device='cpu')
        try:
            x = sampler.sample(shape=shape, num_steps=num_steps)
            assert x.shape == shape, f"输出 shape 不对：{tuple(x.shape)}"
            print(f"   ✅ {sampler.name}: OK")
        except NotImplementedError:
            # TODO 未完成——对 ddim / dpm-solver 是预期的
            print(f"   ⏳ {sampler.name}: TODO 未完成（预期）")
        except Exception as e:
            ok = False
            print(f"   ❌ {sampler.name}: {type(e).__name__}: {e}")

    print(f"\n[4/4] {'全部检查通过 ✅' if ok else '有检查未通过 ❌'}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
