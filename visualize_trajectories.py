"""
可视化不同 sampler 的采样轨迹

固定相同初始噪声 x_T，分别用 DDPM / DDIM / Euler 采样，
保存中间状态 x_t 用于对比可视化。

Project 1 的代码位置：默认自动查找同级目录，也可以用 --project1_path 指定，
或设置环境变量 PROJECT1_PATH（详见 project1_path.py）。
"""

import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from project1_path import add_project1_to_path
from samplers import get_sampler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--samplers', nargs='+', default=['ddpm', 'ddim'])
    parser.add_argument('--steps', type=int, default=50,
                        help='Num steps for non-DDPM samplers')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default='trajectory_compare.png')
    parser.add_argument('--num_show', type=int, default=10,
                        help='How many intermediate steps to display')
    parser.add_argument('--project1_path', type=str, default=None,
                        help='Project 1 代码目录（默认自动查找，见 project1_path.py）')
    args = parser.parse_args()

    p1 = add_project1_to_path(args.project1_path)
    print(f"[project1] {p1}")
    from schedule import DDPMSchedule
    from model import UNet
    from dataset import denormalize

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    ckpt = torch.load(args.ckpt, map_location='cpu')
    cfg = ckpt['config']
    in_channels = cfg['model']['in_channels']
    image_size = cfg['model']['image_size']

    model = UNet(**cfg['model']).to(device)
    schedule = DDPMSchedule(**cfg['diffusion']).to(device)
    model.load_state_dict(ckpt.get('ema', ckpt['model']))
    model.eval()

    shape = (1, in_channels, image_size, image_size)

    # 同一初始噪声（关键！）
    torch.manual_seed(args.seed)
    initial_noise = torch.randn(shape, device=device)

    all_trajectories = {}
    for sampler_name in args.samplers:
        print(f"Sampling with {sampler_name}...")
        sampler = get_sampler(sampler_name, model, schedule, device)
        num_steps = schedule.T if sampler_name == 'ddpm' else args.steps

        # 用同一 initial noise
        # 修改 sample 接口以接受 initial_x
        torch.manual_seed(args.seed)
        with torch.no_grad():
            x = initial_noise.clone()
            timesteps = sampler.get_timesteps(num_steps)
            timesteps_ext = list(timesteps) + [-1]
            traj = [x.clone()]
            for i in range(len(timesteps)):
                t = timesteps_ext[i]
                t_prev = timesteps_ext[i + 1]
                t_tensor = torch.full((1,), t, device=device, dtype=torch.long)
                eps_pred = model(x, t_tensor)
                # DPM-Solver 复杂，简化使用 sample()
                if sampler_name in ('dpm-solver', 'dpm_solver'):
                    x = sampler.sample(shape, num_steps)
                    traj = [initial_noise.clone(), x]
                    break
                else:
                    x = sampler.step(x, eps_pred, t, t_prev)
                    traj.append(x.clone())
        all_trajectories[sampler_name] = traj

    # 可视化：每个 sampler 一行，每行 num_show 个时间步
    fig, axes = plt.subplots(
        len(args.samplers), args.num_show,
        figsize=(2 * args.num_show, 2 * len(args.samplers)),
    )
    if len(args.samplers) == 1:
        axes = [axes]

    for row, sampler_name in enumerate(args.samplers):
        traj = all_trajectories[sampler_name]
        # 均匀采样 num_show 个中间步
        indices = torch.linspace(0, len(traj) - 1, args.num_show).long()
        for col, idx in enumerate(indices):
            x = traj[idx][0]
            x_vis = denormalize(x).cpu().numpy()
            x_vis = x_vis.transpose(1, 2, 0)
            if in_channels == 1:
                axes[row][col].imshow(x_vis[..., 0], cmap='gray')
            else:
                axes[row][col].imshow(x_vis.clip(0, 1))
            axes[row][col].axis('off')
            if col == 0:
                axes[row][col].set_ylabel(sampler_name, rotation=90, size=12)
            if row == 0:
                axes[row][col].set_title(f"step {idx.item()}/{len(traj)-1}")

    plt.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"[saved] {args.output}")


if __name__ == '__main__':
    main()
