"""
Benchmark: FID vs NFE 评估

对多个 sampler、多个步数计算 FID，生成 Pareto 曲线。

用法：
    # 评估 DDIM
    python benchmark.py --sampler ddim --steps 10 20 50 100 \
        --ckpt ../diffusion-project1-ddpm/runs/exp_cifar10_baseline/ckpt/final.pt

    # 同时评估多个 sampler
    python benchmark.py --sampler ddim dpm-solver --steps 10 20 50

Project 1 的代码位置：默认自动查找同级目录，也可以用 --project1_path 指定，
或设置环境变量 PROJECT1_PATH（详见 project1_path.py）。
"""

import argparse
import json
import time
from pathlib import Path

import torch

from project1_path import add_project1_to_path
from samplers import get_sampler


def compute_fid(samples_uint8, real_dataset, num_samples, batch_size, device, in_channels):
    """计算 FID（简化版）."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    from dataset import denormalize

    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    # 喂入生成样本
    fid.update(samples_uint8, real=False)

    # 喂入真实样本
    loader = torch.utils.data.DataLoader(
        real_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, drop_last=False,
    )
    n_real = 0
    for batch in loader:
        if n_real >= num_samples:
            break
        x = batch.to(device)
        x = denormalize(x)
        if in_channels == 1:
            x = x.repeat(1, 3, 1, 1)
        x_uint8 = (x * 255).clamp(0, 255).to(torch.uint8)
        fid.update(x_uint8, real=True)
        n_real += x.shape[0]

    return fid.compute().item()


@torch.no_grad()
def generate_samples(sampler, num_samples, batch_size, shape, in_channels, device):
    """生成 num_samples 个样本，返回 uint8 tensor."""
    from dataset import denormalize

    all_samples = []
    n_generated = 0
    while n_generated < num_samples:
        bs = min(batch_size, num_samples - n_generated)
        cur_shape = (bs, *shape[1:])
        samples = sampler.sample(cur_shape, num_steps=sampler._num_steps)
        samples = denormalize(samples)
        if in_channels == 1:
            samples = samples.repeat(1, 3, 1, 1)
        samples_uint8 = (samples * 255).clamp(0, 255).to(torch.uint8)
        all_samples.append(samples_uint8)
        n_generated += bs
        if n_generated % (batch_size * 10) == 0 or n_generated >= num_samples:
            print(f"    generated {n_generated}/{num_samples}")
    return torch.cat(all_samples, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--sampler', nargs='+', default=['ddim'],
                        choices=['ddpm', 'ddim', 'dpm-solver', 'euler', 'euler-a'])
    parser.add_argument('--steps', nargs='+', type=int, default=[10, 20, 50, 100])
    parser.add_argument('--num_samples', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default='benchmark_results.json')
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--project1_path', type=str, default=None,
                        help='Project 1 代码目录（默认自动查找，见 project1_path.py）')
    args = parser.parse_args()

    # 让 Project 1 的 schedule.py / model/ / dataset.py 可被 import
    p1 = add_project1_to_path(args.project1_path)
    print(f"[project1] {p1}")
    from schedule import DDPMSchedule
    from model import UNet
    from dataset import get_dataset

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载 checkpoint
    ckpt = torch.load(args.ckpt, map_location='cpu')
    cfg = ckpt['config']
    in_channels = cfg['model']['in_channels']
    image_size = cfg['model']['image_size']

    model = UNet(**cfg['model']).to(device)
    schedule = DDPMSchedule(**cfg['diffusion']).to(device)

    # 用 EMA 权重（如有）
    if 'ema' in ckpt:
        model.load_state_dict(ckpt['ema'])
    else:
        model.load_state_dict(ckpt['model'])
    model.eval()

    # 真实数据集
    real_dataset = get_dataset(
        cfg['dataset']['name'], root=args.data_root,
        image_size=image_size, train=True,
    )

    shape = (1, in_channels, image_size, image_size)

    # 评估
    results = []
    for sampler_name in args.sampler:
        for num_steps in args.steps:
            # DDPM 必须用 T 步
            if sampler_name == 'ddpm' and num_steps != schedule.T:
                continue

            print(f"\n[Evaluating] sampler={sampler_name}, NFE={num_steps}")

            sampler = get_sampler(sampler_name, model, schedule, device)
            sampler._num_steps = num_steps

            t0 = time.time()
            samples_uint8 = generate_samples(
                sampler, args.num_samples, args.batch_size, shape, in_channels, device,
            )
            t_sample = time.time() - t0

            t0 = time.time()
            fid = compute_fid(
                samples_uint8, real_dataset, args.num_samples,
                args.batch_size, device, in_channels,
            )
            t_fid = time.time() - t0

            # DPM-Solver-2 每步 NFE=2
            actual_nfe = num_steps * (2 if 'dpm' in sampler_name else 1)

            result = {
                'sampler': sampler_name,
                'num_steps': num_steps,
                'nfe': actual_nfe,
                'fid': fid,
                't_sample': t_sample,
                't_fid': t_fid,
            }
            print(f"  FID = {fid:.4f}, NFE = {actual_nfe}, "
                  f"sample_time = {t_sample:.1f}s")
            results.append(result)

    # 保存结果
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[saved] {output_path}")

    # Pareto 曲线
    print("\n" + "=" * 60)
    print(f"{'Sampler':<15} {'Steps':>8} {'NFE':>8} {'FID':>10}")
    print("=" * 60)
    for r in sorted(results, key=lambda x: (x['sampler'], x['nfe'])):
        print(f"{r['sampler']:<15} {r['num_steps']:>8} {r['nfe']:>8} {r['fid']:>10.4f}")


if __name__ == '__main__':
    main()
