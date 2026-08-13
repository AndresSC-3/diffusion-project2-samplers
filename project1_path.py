"""
定位 Project 1 的代码目录并加入 sys.path。

Project 2 不重新训练模型，而是复用 Project 1 训好的 checkpoint，
因此需要 import Project 1 的 `schedule.py` / `model/` / `dataset.py`。

查找顺序：
    1. 显式传入的 path 参数（对应各脚本的 `--project1_path`）
    2. 环境变量 PROJECT1_PATH
    3. 下列默认候选目录（相对本仓库根目录）

推荐做法：把 Project 1 仓库 clone 到本仓库的**同级目录**，例如

    parent/
    ├── diffusion-ddpm-<你的用户名>/      ← Project 1 作业仓库
    └── diffusion-samplers-<你的用户名>/  ← 本仓库

或者直接设环境变量：

    export PROJECT1_PATH=/abs/path/to/your/project1
"""

import os
import sys
from pathlib import Path

# Project 1 目录必须包含这些文件才算有效
REQUIRED = ['schedule.py', 'dataset.py', 'model']

_REPO_ROOT = Path(__file__).resolve().parent

# 相对本仓库根目录的默认候选位置
DEFAULT_CANDIDATES = [
    '../diffusion-project1-ddpm',
    '../project1_ddpm',
    './project1_ddpm',
]


def _is_project1(path: Path) -> bool:
    return all((path / name).exists() for name in REQUIRED)


def find_project1(explicit: str = None) -> Path:
    """返回 Project 1 代码目录（Path），找不到时抛 FileNotFoundError."""
    tried = []

    for cand in [explicit, os.environ.get('PROJECT1_PATH')]:
        if not cand:
            continue
        p = Path(cand).expanduser().resolve()
        tried.append(str(p))
        if _is_project1(p):
            return p

    # 默认候选：同级目录 / 老的课程材料布局
    for cand in DEFAULT_CANDIDATES:
        p = (_REPO_ROOT / cand).resolve()
        tried.append(str(p))
        if _is_project1(p):
            return p

    # 兼容 GitHub Classroom 的仓库命名（diffusion-ddpm-<username> 等）
    for pattern in ['diffusion-ddpm-*', 'project1-ddpm-*', 'diffusion-project1-*']:
        for p in sorted(_REPO_ROOT.parent.glob(pattern)):
            tried.append(str(p))
            if _is_project1(p):
                return p

    raise FileNotFoundError(
        "找不到 Project 1 的代码目录。\n"
        "请用 --project1_path 指定，或设置环境变量 PROJECT1_PATH。\n"
        f"该目录下应当有：{', '.join(REQUIRED)}\n"
        "已尝试：\n  " + "\n  ".join(tried)
    )


def add_project1_to_path(explicit: str = None) -> Path:
    """把 Project 1 目录插到 sys.path 最前面，返回该目录."""
    p = find_project1(explicit)
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    return p


if __name__ == '__main__':
    print(f"Project 1 目录：{find_project1()}")
