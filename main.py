# 导入必要的库
import glob
import importlib  # 用于动态导入模块
import os  # 文件系统操作
import logging  # 日志管理
from argparse import ArgumentParser  # 命令行参数解析


def _enable_offline_if_cached() -> None:
    """Use cached timm ViT-B/16 weights offline when already present locally."""
    if os.environ.get("HF_HUB_OFFLINE") is not None:
        return
    hub_cache = os.environ.get(
        "HF_HUB_CACHE",
        os.path.join(
            os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface")),
            "hub",
        ),
    )
    snap_dir = os.path.join(hub_cache, "models--timm--vit_base_patch16_224.augreg_in21k", "snapshots", "*")
    if glob.glob(os.path.join(snap_dir, "*.safetensors")) or glob.glob(os.path.join(snap_dir, "*.bin")):
        os.environ["HF_HUB_OFFLINE"] = "1"


_enable_offline_if_cached()

import torch  # PyTorch深度学习框架
import numpy as np  # 数值计算库
from torch.utils.data import DataLoader

# 消除 matplotlib 找不到字体的警告
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# 导入项目模块
from datasets import get_dataset  # 获取数据集的函数
from models import get_all_models  # 获取所有可用模型的函数
from models import get_model  # 获取指定模型的函数
from utils.conf import set_random_seed  # 设置随机种子的函数
from utils.loggers import save_args_to_file  # 保存参数到文件的函数
from utils.args import add_management_args  # 添加管理类参数的函数
from trainer import train_stprompt, test_pretrained_stprompt  # 训练和测试函数
from plot_tendency import plot_res  # 绘制结果趋势图的函数
import trainer as trainer_module


def _noise_ratio_tag(value: float) -> str:
    text = str(float(value))
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _extract_paths_and_labels(dataset):
    paths = []
    labels = []
    if hasattr(dataset, "path"):
        for idx, item in enumerate(getattr(dataset, "path")):
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                paths.append(str(item[0]))
                labels.append(int(item[1]))
            else:
                paths.append(str(idx))
                labels.append(int(item))
        return paths, np.asarray(labels, dtype=np.int64)
    if hasattr(dataset, "targets"):
        raw = getattr(dataset, "targets")
        labels = np.asarray(raw, dtype=np.int64).reshape(-1)
        paths = [str(i) for i in range(len(labels))]
        return paths, labels
    raise ValueError("dataset has neither 'path' nor 'targets', cannot inject label noise")


def _build_noisy_labels(clean_labels, noise_type: str, noise_ratio: float, seed: int):
    labels = np.asarray(clean_labels, dtype=np.int64).reshape(-1)
    if labels.size == 0 or noise_ratio <= 0 or noise_type == "none":
        return labels.copy()
    unique_labels = np.unique(labels)
    if unique_labels.size < 2:
        return labels.copy()
    rng = np.random.default_rng(int(seed))
    n_noisy = int(round(labels.size * float(noise_ratio)))
    if n_noisy <= 0:
        return labels.copy()
    indices = rng.permutation(labels.size)[:n_noisy]
    noisy = labels.copy()
    if noise_type == "symmetric":
        for idx in indices:
            cur = labels[idx]
            candidates = unique_labels[unique_labels != cur]
            noisy[idx] = int(rng.choice(candidates))
    elif noise_type == "asymmetric":
        ordered = sorted(int(x) for x in unique_labels.tolist())
        nxt = {ordered[i]: ordered[(i + 1) % len(ordered)] for i in range(len(ordered))}
        for idx in indices:
            noisy[idx] = nxt[int(labels[idx])]
    else:
        raise ValueError(f"unsupported noise_type: {noise_type}")
    return noisy


class NoisyLabelDataset:
    def __init__(self, base_dataset, noisy_labels):
        self.base_dataset = base_dataset
        self.noisy_labels = np.asarray(noisy_labels, dtype=np.int64).reshape(-1)
        self.path = getattr(base_dataset, "path", None)
        self.mode = getattr(base_dataset, "mode", "train")

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        sample = self.base_dataset[index]
        noisy_label = int(self.noisy_labels[index])
        if isinstance(sample, tuple):
            sample = list(sample)
            if len(sample) >= 2:
                sample[1] = noisy_label
            return tuple(sample)
        if isinstance(sample, list):
            if len(sample) >= 2:
                sample[1] = noisy_label
            return sample
        return sample

    def __getattr__(self, name):
        return getattr(self.base_dataset, name)


def _save_noise_label_txt(output_dir: str, dataset_name: str, stage: str, noise_type: str, noise_ratio: float, paths, clean_labels, noisy_labels):
    os.makedirs(output_dir, exist_ok=True)
    ratio_tag = _noise_ratio_tag(noise_ratio)
    clean_file = os.path.join(output_dir, f"{dataset_name}_{stage}_clean.txt")
    noisy_file = os.path.join(output_dir, f"{dataset_name}_{stage}_{noise_type}_{ratio_tag}.txt")
    with open(clean_file, "w", encoding="utf-8") as f:
        for p, y in zip(paths, clean_labels):
            f.write(f"{p} {int(y)}\n")
    with open(noisy_file, "w", encoding="utf-8") as f:
        for p, y in zip(paths, noisy_labels):
            f.write(f"{p} {int(y)}\n")
    return clean_file, noisy_file


def inject_noise_into_dataloader(dataloader, config, dataset_name: str, stage: str, output_dir: str, stage_idx: int):
    noise_type = str(config.get("noise_type", "none"))
    noise_ratio = float(config.get("noise_ratio", 0.0))
    seed = int(config.get("seed", 3407))
    base_dataset = dataloader.dataset
    paths, clean_labels = _extract_paths_and_labels(base_dataset)
    
    noisy_labels = _build_noisy_labels(clean_labels, noise_type=noise_type, noise_ratio=noise_ratio, seed=seed + int(stage_idx) * 100003)
    clean_file, noisy_file = _save_noise_label_txt(
        output_dir=output_dir,
        dataset_name=dataset_name,
        stage=stage,
        noise_type=noise_type,
        noise_ratio=noise_ratio,
        paths=paths,
        clean_labels=clean_labels,
        noisy_labels=noisy_labels,
    )

    noisy_dataset = NoisyLabelDataset(base_dataset, noisy_labels)
    noisy_loader = DataLoader(
        noisy_dataset,
        batch_size=dataloader.batch_size,
        shuffle=True,
        num_workers=dataloader.num_workers,
        collate_fn=dataloader.collate_fn,
        pin_memory=dataloader.pin_memory,
        drop_last=dataloader.drop_last,
    )
    return noisy_loader, clean_file, noisy_file


def main():
    """
    ST-Prompt项目的主函数
    负责解析命令行参数、初始化模型和数据集，并执行训练或测试
    """
    
    # 配置CUDA参数，关闭基准测试以确保结果可复现
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # 创建命令行参数解析器
    parser = ArgumentParser(description='ST-Prompt', allow_abbrev=False)
    
    # 添加模型选择参数
    parser.add_argument('--model', type=str, 
                        default='stprompt_vit',  # 默认使用ST-Prompt ViT模型
                        help='Model name.', choices=get_all_models())  # 可用模型列表
    
    # 添加加载最佳参数的参数
    parser.add_argument('--load_best_args', action='store_true',
                        help='Loads the best arguments for each method, '
                             'dataset and memory buffer.')
    
    # 添加管理类参数（如输出路径、日志等）
    add_management_args(parser)

    # 解析已知参数，用于动态导入模型模块
    args = parser.parse_known_args()[0]
    
    # 动态导入指定的模型模块
    mod = importlib.import_module('models.' + args.model)
    
    # 获取模型模块中的参数解析器
    get_parser = getattr(mod, 'get_parser')
    parser = get_parser()
    
    # 重新解析所有参数，包括模型特定的参数
    args = parser.parse_args()

    def _has_noise_group(path: str) -> bool:
        norm = os.path.normpath(path)
        parts = [p for p in norm.split(os.sep) if p]
        return any(p.startswith("noise_") or p.startswith("noise=") for p in parts)

    if (
        args.label_noise_type in ["symmetric", "asymmetric"]
        and args.label_noise_rate > 0
        and not _has_noise_group(args.output_path)
    ):
        ratio_tag = _noise_ratio_tag(args.label_noise_rate)
        args.output_path = os.path.join(
            args.output_path,
            f"noise_{args.label_noise_type}_{ratio_tag}_nseed{args.label_noise_seed}",
        )

    trainer_module.inject_noise_into_dataloader = inject_noise_into_dataloader
    
    # 设置随机种子，确保实验可复现
    if args.seed is not None:
        set_random_seed(args.seed)
    
    # 加载数据集
    dataset = get_dataset(args)
    
    # 获取数据集的骨干网络
    backbone = dataset.get_backbone()
    
    # 获取数据集的损失函数
    loss = dataset.get_loss()
    
    # 创建模型实例
    model = get_model(args, backbone, loss, dataset.get_transform()) 
    
    # 设置设备（GPU优先）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    model.device = device

    # 将参数保存到文件
    save_args_to_file(args)
    
    # 根据参数执行训练或测试
    if args.evaluate:
        # 执行测试
        test_pretrained_stprompt(model, dataset, args)
    else:
        # 执行训练
        train_stprompt(model, dataset, args)
        # 绘制训练结果趋势图
        plot_res(os.path.join(args.output_path, args.info, 'results'))

# 程序入口
if __name__ == '__main__':
    main()
