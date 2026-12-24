# trainer.py - ST-Prompt模型训练、评估和可视化模块
# 该文件包含了ST-Prompt模型的主要训练循环、评估函数和可视化工具

# Python标准库
import time      # 用于计时
import sys       # 系统相关操作
import gc        # 垃圾回收
import os        # 文件系统操作（visual_features中使用）
from argparse import Namespace  # 命令行参数命名空间
from typing import Tuple        # 类型提示

# 第三方库
import torch       # PyTorch深度学习框架
import numpy as np # 数值计算库
import matplotlib.pyplot as plt  # 数据可视化
import cv2         # 计算机视觉库

# 项目自定义模块
from utils.status import progress_bar, create_stash  # 进度条和模型状态存储
from utils.tb_logger import *  # TensorBoard日志记录
from utils.loggers import *     # 日志记录工具
from utils.loggers import CsvLogger  # CSV日志记录器
from models.utils.continual_model import ContinualModel  # 持续学习模型基类
from datasets.utils.continual_dataset import ContinualDataset  # 持续学习数据集基类
from datasets import get_dataset  # 获取数据集的函数
from utils.map import MAP  # 平均精度计算工具


def inject_noise_into_dataloader(*args, **kwargs):
    raise RuntimeError("inject_noise_into_dataloader is expected to be patched by main.py before training")

def mask_classes(outputs: torch.Tensor, dataset: ContinualDataset, k: int) -> None:
    """
    屏蔽除当前任务外的所有类别的输出概率
    
    参数:
        outputs: 模型输出的logits张量，形状为[batch_size, num_classes]
        dataset: 持续学习数据集实例
        k: 当前任务的索引
    
    功能:
        将输出中不属于当前任务k的所有类别的logits设置为负无穷，
        确保模型在推理时只考虑当前任务的类别
    """
    outputs[:, 0:k * dataset.N_CLASSES_PER_TASK] = -float('inf')  # 屏蔽任务k之前的所有类别
    outputs[:, (k + 1) * dataset.N_CLASSES_PER_TASK:] = -float('inf')  # 屏蔽任务k之后的所有类别



def evaluate_stprompt(model: ContinualModel, dataset: ContinualDataset, 
                        args: Namespace, t, last=False) -> Tuple[list, list]:
    """
    评估模型在特定任务上的性能
    
    参数:
        model: 持续学习模型实例
        dataset: 持续学习数据集实例
        args: 命令行参数命名空间
        t: 当前任务的索引
        last: 是否为最后一个任务的评估，用于特殊处理
    
    返回:
        accs: 每个测试域的准确率列表
        accs_mask_classes: 每个测试域的掩码类别准确率列表
    
    功能:
        1. 将模型切换到评估模式
        2. 如果启用了EMA，应用EMA权重
        3. 获取当前任务的测试数据加载器
        4. 遍历每个测试域，计算准确率
        5. 如果是最后一个任务，还会计算域匹配准确率
        6. 恢复模型的训练状态
        7. 返回每个域的准确率结果
    """
    status = model.net.training  # 保存模型当前的训练状态
    model.net.eval()  # 将模型切换到评估模式
    accs, accs_mask_classes = [], []  # 初始化准确率列表

    # 使用EMA（指数移动平均）权重进行评估
    if args.use_ema or args.use_ema_c:
        if args.ema_after_domain_2 and 0 == t:  # 如果设置了从第二个域开始使用EMA且当前是第一个域，则跳过
            pass
        else:
            model.ema_before_eval(t)  # 应用EMA权重

    test_loaders = dataset.get_test_dataloaders(t)

    dump_correct_predictions = bool(getattr(args, "dump_correct_predictions", False))
    dump_only_new_domains = bool(getattr(args, "dump_only_new_domains", True))
    dump_dir = os.path.join(args.output_path, args.info)
    if dump_correct_predictions:
        os.makedirs(dump_dir, exist_ok=True)

    with torch.no_grad():  # 禁用梯度计算以提高效率
        keys_all = []  # 存储所有样本的prompt键
        domains_all = []  # 存储所有样本的域标签
        for k, test_loader in enumerate(test_loaders):
            if last and k == len(test_loaders) - 1 and not dump_correct_predictions:  # 如果是最后一个任务且当前是最后一个域，则跳过
                continue
            correct, correct_mask_classes, total = 0.0, 0.0, 0.0  # 初始化准确率计数器
            domain_dataset = test_loader.dataset
            domain_paths = []
            if dump_correct_predictions and hasattr(domain_dataset, "path"):
                for x in getattr(domain_dataset, "path", []):
                    if isinstance(x, (list, tuple)) and len(x) > 0:
                        domain_paths.append(str(x[0]))
            domain_cursor = 0
            correct_names = []
            
            print(f"*******domian {k} *******")  # 打印当前评估的域
            tmp = 0
            for data in test_loader:
                tmp += 1
                if tmp % 50 == 0:  # 每50个批次打印一次进度
                    print(tmp, " / ", len(test_loader))
                inputs, labels = data
                inputs, labels = inputs.to(model.device), labels.to(model.device)  # 将数据移到模型设备上
                outputs, keys = model.forward_model(inputs)  # 模型前向传播，获取输出和prompt键
                _, pred = torch.max(outputs.data, 1)  # 获取预测类别
                correct += torch.sum(pred == labels).item()  # 计算正确预测的数量
                
                total += labels.shape[0]  # 累计样本总数
                _, pred = torch.max(outputs.data, 1)  # 再次计算预测类别（可能是冗余代码）
                correct_mask_classes += torch.sum(pred == labels).item()  # 计算掩码类别的正确预测数量

                if dump_correct_predictions:
                    matches = (pred == labels).detach().cpu()
                    batch_size = labels.shape[0]
                    for bi in range(batch_size):
                        if bool(matches[bi].item()):
                            sample_idx = domain_cursor + bi
                            if sample_idx < len(domain_paths):
                                correct_names.append(os.path.basename(domain_paths[sample_idx]))
                    domain_cursor += batch_size
                
                if last:  # 如果是最后一个任务，保存prompt键和域标签用于后续分析
                    keys_all.append(keys)
                    domains_all.append(torch.ones_like(keys.view(-1)) * k)
                    
            
            accs.append(correct / total * 100)  # 计算当前域的准确率并添加到列表
            accs_mask_classes.append(correct_mask_classes / total * 100)  # 计算掩码类别的准确率
            if dump_correct_predictions and (not dump_only_new_domains or k > 0):
                out_file = os.path.join(dump_dir, f"correct_predictions_task{k}.txt")
                with open(out_file, "w", encoding="utf-8") as f:
                    if len(correct_names) > 0:
                        f.write("\n".join(correct_names) + "\n")
    
    consistency = False  # 是否计算域一致性的标志
    if last and consistency:
        keys_all = torch.cat(keys_all)  # 统计prompt的域一致性
        keys_all = keys_all // args.prompt_per_task  # 计算域索引
        first_id = keys_all[:, :1]
        first_id = first_id + keys_all * 0  # 广播第一个键到所有位置
        res = first_id != keys_all  # 检查同一批样本中是否使用了不同域的prompt
        res = res.sum(-1).float()
        print("seed:", args.seed)
        print("cross domain prompt sampling rate", res.sum().item() / len(res))  # 打印跨域prompt采样率
    
    if last:  # 如果是最后一个任务，计算域匹配准确率
        keys_all = [x.view(-1) for x in keys_all]
        keys_all = torch.cat(keys_all) // args.prompt_per_task  # 计算每个样本使用的prompt对应的域
        domains_all = torch.cat(domains_all)  # 拼接所有样本的真实域标签
        res = (keys_all == domains_all).float()  # 计算prompt域与真实域的匹配情况
        
        print("domain match correct rate", res.sum().item() / len(res))  # 打印域匹配准确率
    
    model.net.train(status)  # 恢复模型的训练状态

    # 恢复原始权重（如果使用了EMA）
    if args.use_ema or args.use_ema_c:
        if args.ema_after_domain_2 and 0 == t:
            pass
        else:
            model.ema_after_eval()

    # 四舍五入准确率到两位小数
    l = len(accs)
    for i in range(l):
        accs[i] = round(accs[i], 2)
        accs_mask_classes[i] = round(accs_mask_classes[i], 2)

    return accs, accs_mask_classes


def test_pretrained_stprompt(model: ContinualModel, dataset: ContinualDataset,
          args: Namespace) -> None:
    """
    测试预训练的ST-Prompt模型
    
    参数:
        model: 持续学习模型实例
        dataset: 持续学习数据集实例
        args: 命令行参数命名空间
    
    功能:
        1. 将模型加载到指定设备
        2. 加载预训练的prompt、模型权重和EMA权重（如果有）
        3. 清除GPU缓存以释放内存
        4. 评估模型在最后一个任务上的性能
        5. 打印和记录评估结果
    """
    # 可视化功能（已注释掉）
    # visual_features(model,dataset, args)
    # visual_prompts(model,dataset, args)
    # exit(0)
    
    model.net.to(model.device)  # 将模型加载到指定设备
    print(model.device)  # 打印当前使用的设备
    
    results, results_mask_classes = [], []  # 初始化结果列表
    
    model_stash = create_stash(model, args, dataset)  # 创建模型状态存储
    
    # 加载最后一个任务的预训练参数
    model.load_prompt_from_file(dataset.N_TASKS - 1)  # 加载prompt
    model.load_model_from_file(dataset.N_TASKS - 1)  # 加载模型权重
    model.load_ema_from_file(dataset.N_TASKS - 1)  # 加载EMA权重
    t = dataset.N_TASKS - 1  # 设置当前任务为最后一个任务
            
    torch.cuda.empty_cache()  # 清除GPU缓存以释放内存
    
    # 热力图可视化代码（已注释掉）
    # ''' the code for heatmap visualize'''
    # from utils.visualize_attention import visyalize_compare
    # import copy
    # compared_model=copy.deepcopy(model)
    # compared_model.args.info='DomainNet' #'ImageNetR'
    # compared_model.load_prompt_from_file(dataset.N_TASKS-1)
    # compared_model.load_model_from_file(dataset.N_TASKS-1)
    # compared_model.load_ema_from_file(dataset.N_TASKS-1)
    # accs = visyalize_compare(model,compared_model, dataset, args, t, last=True)
    # exit(0)
    
    # 打乱prompt的代码（已注释掉）
    # model.shuffle_prompt(t)

    # 评估模型在最后一个任务上的性能
    accs = evaluate_stprompt(model, dataset, args, t, last=True)
    results.append(accs[0])  # 保存准确率结果
    results_mask_classes.append(accs[1])  # 保存掩码类别准确率结果
    
    mean_acc = np.mean(accs, axis=1)  # 计算平均准确率
    print(accs)  # 打印准确率结果
    print_mean_accuracy(args, mean_acc, t + 1, dataset.SETTING)  # 打印平均准确率
    # save_mean_accuracy_to_file(mean_acc, t + 1, dataset.SETTING, args, t, accs, loss)  # 保存结果到文件（已注释掉）
    
    # 冻结G Prompt的代码（已注释掉）
    # # freeze G Prompt
    # if t == 0 and args.freeze_g_prompt:
    #     model.set_g_prompt_not_update()

    # model_stash['mean_accs'].append(mean_acc)  # 将平均准确率添加到模型状态存储（已注释掉）
      

class AverageMeter(object):
    """用于计算和存储平均值、当前值、总和以及计数的工具类"""

    def __init__(self):
        """初始化所有统计值为0"""
        self.val = 0   # 当前值
        self.avg = 0   # 平均值
        self.sum = 0   # 总和
        self.count = 0 # 计数

    def reset(self):
        """重置所有统计值为0"""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        """
        更新统计值
        
        参数:
            val: 当前批次的值
            n: 当前批次的样本数量，默认为1
        """
        self.val = val  # 更新当前值
        self.sum += val * n  # 更新总和
        self.count += n  # 更新计数
        self.avg = self.sum / self.count  # 重新计算平均值
def train_stprompt(model: ContinualModel, dataset: ContinualDataset,
          args: Namespace) -> None:
    """
    ST-Prompt模型的训练流程，包括任务循环、模型训练、评估和结果记录
    
    参数:
        model: 持续学习模型实例，包含ST-Prompt相关功能
        dataset: 持续学习数据集实例，提供多任务数据
        args: 命令行参数命名空间，控制训练配置
    
    训练流程:
        1. 将模型加载到指定设备
        2. 初始化结果列表和模型状态存储
        3. 对每个任务执行以下操作:
            a. 收集垃圾释放内存
            b. 将模型设置为训练模式
            c. 获取当前任务的训练数据加载器
            d. 初始化优化器
            e. 执行多个epoch的训练循环:
                i. 遍历训练数据批次
                ii. 执行模型观察(forward + backward + update)
                iii. 计算和记录批次处理时间
                iv. 根据配置更新EMA参数
                v. 显示训练进度条
            f. 根据配置在epoch或task级别更新EMA参数
            g. 保存当前任务的模型和prompt
            h. 评估模型性能
            i. 记录评估结果
            j. 如果需要，冻结G Prompt
        4. 计算总训练时间
    """
    # 可视化功能（已注释掉）
    # visual_features(model,dataset, args)
    # visual_prompts(model,dataset, args)
    # exit(0)
    
    # 将模型加载到指定设备
    model.net.to(model.device)
    print(model.device)
    
    # 初始化结果列表
    results, results_mask_classes = [], []
    
    # 创建模型状态存储
    model_stash = create_stash(model, args, dataset)
    
    print(file=sys.stderr)
    start_time = time.time()  # 记录训练开始时间

    start_task = int(getattr(args, "resume_task", 0) or 0)
    if start_task < 0 or start_task >= dataset.N_TASKS:
        raise ValueError(f"resume_task must be in [0, {dataset.N_TASKS - 1}], got {start_task}")
    if start_task > 0:
        prev_task = start_task - 1
        model.load_prompt_from_file(prev_task)
        model.load_model_from_file(prev_task)
        if args.use_ema_c and args.save_ema:
            model.load_ema_from_file(prev_task)
    task_epoch_overrides = {}
    overrides_str = str(getattr(args, "task_epoch_overrides", "") or "").strip()
    if overrides_str:
        for pair in overrides_str.split(","):
            pair = pair.strip()
            if not pair:
                continue
            if ":" not in pair:
                raise ValueError(f"Invalid task_epoch_overrides item: {pair}")
            k, v = pair.split(":", 1)
            task_id = int(k.strip())
            epoch_num = int(v.strip())
            if task_id < 0 or task_id >= dataset.N_TASKS:
                raise ValueError(f"task_epoch_overrides task_id out of range: {task_id}")
            if epoch_num <= 0:
                raise ValueError(f"task_epoch_overrides epoch must be > 0: {epoch_num}")
            task_epoch_overrides[task_id] = epoch_num
    
    # 任务循环：遍历所有任务
    for t in range(start_task, dataset.N_TASKS):
        gc.collect()  # 收集垃圾释放内存
        model.net.train()  # 将模型设置为训练模式
        
        train_loader = dataset.get_data_loaders(task_id=t)

        if args.label_noise_type in ["symmetric", "asymmetric"] and args.label_noise_rate > 0:
            noise_output_dir = os.path.join(args.output_path, args.info, "noise_labels")
            
            # Build config for noise injection
            noise_config = {
                "noise_type": args.label_noise_type,
                "noise_ratio": args.label_noise_rate,
                "seed": args.label_noise_seed
            }
            
            train_loader, clean_file, noisy_file = inject_noise_into_dataloader(
                dataloader=train_loader,
                config=noise_config,
                dataset_name=f"{args.dataset}_task{t}",
                stage=f"task{t}_train",
                output_dir=noise_output_dir,
                stage_idx=t,
            )
            print(
                "NOISE_APPLIED dataset=%s task=%s stage=%s type=%s rate=%s seed=%s clean=%s noisy=%s"
                % (
                    args.dataset,
                    t,
                    "train",
                    args.label_noise_type,
                    args.label_noise_rate,
                    args.label_noise_seed,
                    clean_file,
                    noisy_file,
                )
            )
        
        if t > 0 and getattr(args, "new_lr", -1) > 0:
            model.lr = args.new_lr
        else:
            model.lr = args.lr

        # 初始化优化器
        model.init_opt(args, t, train_loader)
        
        task_epochs = args.n_epochs
        if t == 0 and getattr(args, "base_n_epochs", -1) > 0:
            task_epochs = args.base_n_epochs
        elif t > 0 and getattr(args, "new_n_epochs", -1) > 0:
            task_epochs = args.new_n_epochs
        if getattr(args, "late_new_n_epochs", -1) > 0 and t >= max(1, getattr(args, "late_new_start_task", -1)):
            task_epochs = args.late_new_n_epochs
        if t in task_epoch_overrides:
            task_epochs = task_epoch_overrides[t]

        # Epoch循环：每个任务训练多个epoch
        for epoch in range(task_epochs):
            epoch_start = time.time()
            batch_avg = AverageMeter()  # 用于计算批次平均处理时间
            start = time.time()
            
            # 批次循环：遍历当前epoch的所有训练数据
            for i, data in enumerate(train_loader):
                inputs, labels, not_aug_inputs = data
                # 将数据移到模型设备上
                inputs, labels = inputs.to(model.device), labels.to(model.device)
                
                # 模型观察：执行前向传播、反向传播和参数更新
                loss = model.observe(inputs, labels, dataset, t)
                
                end = time.time()
                elapsed_time = (end - start)  # 计算当前批次处理时间
                batch_avg.update(elapsed_time)

                # 如果启用了自适应EMA_c，计算G变化
                if args.adapt_ema_c:
                    model.cal_g_change()

                # 批次级别的EMA_c更新
                if args.use_ema_c and args.update_ema_c == 'batch':
                    model.ema_c.update()
                # 批次级别的EMA_g更新
                if args.use_ema and args.update_ema_g == 'batch':
                    model.update_ema_g()

                # 显示训练进度条
                progress_bar(i, len(train_loader), epoch, t, loss, args)
                
                model_stash['batch_idx'] = i + 1
                
                start = time.time()
                
            # 更新模型状态存储的epoch和batch索引
            model_stash['epoch_idx'] = epoch + 1
            model_stash['batch_idx'] = 0

            # epoch级别的EMA_c更新
            if args.use_ema_c and args.update_ema_c == 'epoch':
                model.ema_c.update()
            # epoch级别的EMA_g更新
            if args.use_ema and args.update_ema_g == 'epoch':
                model.update_ema_g()

            print("batch time:", batch_avg.avg)  # 打印当前epoch的平均批次处理时间

        # task级别的EMA_c更新
        if args.use_ema_c and args.update_ema_c == 'task':
            model.ema_c.update()
        # task级别的EMA_g更新
        if args.use_ema and args.update_ema_g == 'task':
            model.update_ema_g()

        # 更新模型状态存储的任务和epoch索引
        model_stash['task_idx'] = t + 1
        model_stash['epoch_idx'] = 0
        
        # 如果配置了第二个域之后使用EMA且当前是第一个域，则重新初始化EMA
        if args.ema_after_domain_2 and 0 == t:
            print("*"*40)
            print("escape ema at the first domain")
            model.re_init_ema()
            # exit(0)

        # 保存当前任务的prompt和模型
        if args.save_prompt and args.model != 'finetune_vit' and args.model != "classifier_vit":
            model.save_prompt_to_file(t)
        if args.save_model:
            model.save_model_to_file(t)
        if args.use_ema_c and args.save_ema:
            model.save_ema_to_file(t)
            
        torch.cuda.empty_cache()  # 清空GPU缓存释放内存

        # 评估当前任务的模型性能
        accs = evaluate_stprompt(model, dataset, args, t)
        results.append(accs[0])
        results_mask_classes.append(accs[1])
        
        # 计算平均准确率并打印
        mean_acc = np.mean(accs, axis=1)
        print_mean_accuracy(args, mean_acc, t + 1, dataset.SETTING)
        # 保存平均准确率到文件
        save_mean_accuracy_to_file(mean_acc, t + 1, dataset.SETTING, args, t, accs, loss)
        
        # 如果是第一个任务且需要冻结G Prompt，则执行冻结操作
        if t == 0 and args.freeze_g_prompt:
            model.set_g_prompt_not_update()

        # 将平均准确率添加到模型状态存储
        model_stash['mean_accs'].append(mean_acc)
        tmp = time.time() - start_time  # 计算当前任务完成后的累积训练时间

    running_time = time.time() - start_time  # 计算总训练时间

def visual_features(model: ContinualModel, dataset: ContinualDataset,
          args: Namespace) -> None:
    """
    可视化模型提取的特征，使用TSNE降维将高维特征投影到2D空间进行展示
    
    参数:
        model: 持续学习模型实例，包含特征提取功能
        dataset: 持续学习数据集实例，提供多任务数据
        args: 命令行参数命名空间，控制可视化配置
    
    功能流程:
        1. 将模型加载到指定设备并设置为评估模式
        2. 为不同任务准备颜色和标记样式
        3. 循环处理每个任务，提取特征并存储
        4. 使用TSNE算法将高维特征降维到2D空间
        5. 绘制特征散点图，根据任务和类别区分颜色和标记
        6. 保存可视化结果图像
    """
    # 将模型加载到指定设备
    model.net.to(model.device)
    model.eval()  # 设置模型为评估模式
    print(model.device)  # 打印当前使用的设备
    
    # 准备不同任务和类别的颜色和标记样式
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'purple', 'orange', 'brown', 'pink', 'gray', 'olive', 'cyan', 'lime']
    markers=['v','s','o','^','p','D']
    results, results_mask_classes = [], []
    
    model_stash = create_stash(model, args, dataset)  # 创建模型状态存储
    
    print(file=sys.stderr)
    start_time = time.time()  # 记录特征提取开始时间
    
    all_feats = {}  # 存储所有任务的特征和标签
    # 任务循环：遍历所有任务
    for t in range(dataset.N_TASKS):
        gc.collect()  # 收集垃圾释放内存
        model.net.train()  # 将模型设置为训练模式
        
        train_loader = dataset.get_data_loaders(task_id=t)
        
        feats = []  # 存储当前任务的特征
        Labels = []  # 存储当前任务的标签
        
        epoch_start = time.time()
        # 遍历当前任务的训练数据
        for i, data in enumerate(train_loader):
            inputs, labels, not_aug_inputs = data
            inputs, labels = inputs.to(model.device), labels.to(model.device)  # 将数据移到模型设备上
            
            # 提取特征：使用模型的forward_features方法获取中间层表示
            representations = model.net.forward_features(inputs)  # [batch_size, num_tokens, hidden_dim]
            query = representations[:, 1, :]  # 取第1个token作为查询特征
            feats.append(query.cpu())  # 将特征移到CPU并存储
            Labels.append(labels.cpu())  # 将标签移到CPU并存储
        
        # 将当前任务的特征和标签合并并存储
        all_feats[t] = {
                "feats": torch.cat(feats),
                "labels": torch.cat(Labels)
            }
                
    running_time = time.time() - start_time  # 计算特征提取总时间
    print("feature extraction time...", running_time)
    
    # 导入可视化相关库
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from matplotlib import rcParams
    import random
    
    # 配置matplotlib参数
    config = {
    #"font.family":'serif',
    "font.size": 18,
    "mathtext.fontset":'stix',
    #"font.serif": ['SimSun'],
    }
    rcParams.update(config)
    plt.rcParams["font.family"] = "Times New Roman"  # 设置字体为Times New Roman
    
    # 准备可视化数据
    selected_feats = []  # 存储选择的特征
    selected_labels = []  # 存储选择的标签
    domain_ids = []  # 存储领域/任务ID
    vis_num = 200  # 每个任务可视化的样本数量
    class_id = [1,2,3,4,5]  # 要可视化的类别ID列表
    
    # 从每个任务中选择特征和标签
    for t in range(dataset.N_TASKS):
        feats = all_feats[t]['feats']
        labels = all_feats[t]['labels']
        
        # 如果指定了要可视化的类别ID，则过滤数据
        if class_id is not None:
            Keep = labels < -1  # 初始化为False
            for c_id in class_id:
                Keep = Keep + (labels == c_id)  # 或运算，保留指定类别的样本
            labels = labels[Keep]  # 过滤标签
            feats = feats[Keep]  # 过滤特征
        
        # 如果有足够的样本，选择前vis_num个
        if len(feats) > 0:
            selected_feats.append(feats[:vis_num])
            selected_labels.append(labels[:vis_num])
            domain_ids.append(torch.ones(len(feats[:vis_num])) * t)  # 为每个样本添加任务ID
    
    # 将选择的特征、标签和任务ID合并为numpy数组
    selected_feats = torch.cat(selected_feats).numpy()
    selected_labels = torch.cat(selected_labels).numpy().astype('int64')
    domain_ids = torch.cat(domain_ids).numpy().astype('int64')
    
    # 使用TSNE算法将高维特征降维到2D空间
    tsne_2D = TSNE(n_components=2, init='pca', random_state=0)
    feature_2D = tsne_2D.fit_transform(selected_feats)
    
    # 归一化特征到[0, 1]范围
    x_min, x_max = np.min(feature_2D, 0), np.max(feature_2D, 0)
    feature_2D = (feature_2D - x_min) / (x_max - x_min)
    plt.cla()  # 清除当前图形
    
    # 绘制散点图
    if class_id is not None:
        # 如果指定了类别，随机打乱顺序以便更好地可视化
        unique_list = list(range(len(feature_2D)))
        random.shuffle(unique_list)
        
        for i in unique_list:
            plt.scatter(
                    feature_2D[i, 0],  # x坐标
                    feature_2D[i, 1],  # y坐标
                    c=[colors[domain_ids[i]]],  # 颜色表示任务
                    edgecolors='black',  # 黑色边框
                    marker=markers[selected_labels[i]],  # 标记表示类别
                    linewidths=1.0,  # 边框宽度
                    s=20  # 散点大小
            )
    else:
        # 如果没有指定类别，只根据任务绘制散点
        plt.scatter(
                feature_2D[:, 0],  # x坐标
                feature_2D[:, 1],  # y坐标
                c=[colors[d_id] for d_id in domain_ids],  # 颜色表示任务
                edgecolors='black',  # 黑色边框
                # marker=[markers[l_id] for l_id in selected_labels],
                linewidths=1.0,  # 边框宽度
                s=20  # 散点大小
        )

    


    # print(i)
    plt.gca().spines['right'].set_color('darkgrey')
    plt.gca().spines['left'].set_color('darkgrey')
    plt.gca().spines['bottom'].set_color('darkgrey')
    plt.gca().spines['top'].set_color('darkgrey')
    plt.gca().spines['left'].set_linewidth(1.5)
    plt.gca().spines['right'].set_linewidth(1.5)
    plt.gca().spines['bottom'].set_linewidth(1.5)
    plt.gca().spines['top'].set_linewidth(1.5)
    plt.tight_layout()
    plt.xticks([])  # 去掉x轴
    plt.yticks([])  # 去掉y轴
    plt.axis('off')
    
    if class_id is not None:
        save_name = os.path.join(args.output_path,args.info, 'vis_class.png')
    else:
        save_name = os.path.join(args.output_path,args.info, 'vis.png')
    # save_name=method+'_'+dataset_name+'_'+str(j)+'.png'
    # save_name='visual_results/'+method+'/'+method+'_'+dataset_name+'_'+str(j)+'.png'
    
    plt.savefig(save_name)


def visual_prompt_keys(model: ContinualModel, dataset: ContinualDataset,
          args: Namespace) -> None:
    """
    可视化ST-Prompt模型中不同任务的Prompt键的分布情况
    
    该函数加载训练好的Prompt，提取不同任务的Prompt键，使用TSNE将高维键特征降维到2D空间
    并绘制散点图，直观展示不同任务Prompt键的分布和差异。
    
    参数:
        model: ContinualModel - 持续学习模型实例
        dataset: ContinualDataset - 数据集实例
        args: Namespace - 命令行参数和配置
    """
    # 将模型移到指定设备并设置为评估模式
    model.net.to(model.device)
    model.eval()
    print(model.device)  # 打印当前使用的设备
    
    # 定义可视化使用的颜色和标记
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'purple', 'orange', 'brown', 'pink', 'gray', 'olive', 'cyan', 'lime']
    markers=['v','s','o','^','p','D']
    results, results_mask_classes = [], []
    
    print(file=sys.stderr)
    start_time = time.time()  # 记录开始时间
    
    # 加载训练好的Prompt参数
    # model.load_model_from_file(dataset.N_TASKS-1)  # 加载完整模型（已注释）
    # model.load_ema_from_file(dataset.N_TASKS-1)  # 加载EMA权重（已注释）
    model.load_prompt_from_file(dataset.N_TASKS-1)  # 只加载Prompt参数  
      
    # 导入可视化所需库
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from matplotlib import rcParams
    import random
    
    # 设置matplotlib配置
    config = {
    #"font.family":'serif',  # 字体族设置（已注释）
    "font.size": 18,  # 字体大小
    "mathtext.fontset":'stix',  # 数学文本字体
    #"font.serif": ['SimSun'],  # 衬线字体设置（已注释）
    }
    rcParams.update(config)
    plt.rcParams["font.family"] = "Times New Roman"  # 设置默认字体为Times New Roman
    
    # vis_num=200  # 可视化样本数量（已注释）
    # class_id=[1,2,3,4,5]  # 指定要可视化的类别（已注释）
    layers=[0]  # 要可视化的层索引列表
    
    # 遍历每个要可视化的层
    for l_id in layers:
        selected_feats = []  # 存储选择的特征
        selected_labels = []  # 存储选择的标签
        domain_ids = []  # 存储领域/任务ID
        
        # 遍历所有任务
        for t in range(dataset.N_TASKS):
            # 提取当前任务的Prompt键
            feats = model.pool.key_list[l_id][t*args.prompt_per_task:(t+1)*args.prompt_per_task]
            # print(feats)  # 打印特征（已注释）
        
            # 将特征和领域ID添加到列表
            selected_feats.append(torch.stack(feats))  # 将列表转换为张量并添加
            domain_ids.append(torch.ones(len(feats))*t)  # 为当前任务的所有特征添加领域ID
        
        # 合并所有特征和领域ID
        selected_feats = torch.cat(selected_feats).detach().cpu().numpy()  # 转换为numpy数组
        domain_ids = torch.cat(domain_ids).numpy().astype('int64')  # 转换为numpy数组并转换类型
        
        # 使用TSNE将高维特征降维到2D空间
        tsne_2D = TSNE(n_components=2, init='pca', random_state=0)  # 初始化TSNE模型
        feature_2D = tsne_2D.fit_transform(selected_feats)  # 执行降维
        
        # 归一化特征到[0, 1]范围
        x_min, x_max = np.min(feature_2D, 0), np.max(feature_2D, 0)
        feature_2D = (feature_2D - x_min) / (x_max - x_min)
        plt.cla()  # 清除当前图形
        
        # 绘制散点图
        plt.scatter(
                feature_2D[:, 0],  # x坐标
                feature_2D[:, 1],  # y坐标
                c=[colors[d_id] for d_id in domain_ids],  # 颜色表示任务
                edgecolors='black',  # 黑色边框
                # marker=[markers[l_id] for l_id in selected_labels],  # 标记表示类别（已注释）
                linewidths=1.0,  # 边框宽度
                s=20  # 散点大小
        )    

        # 设置图形样式
        plt.gca().spines['right'].set_color('darkgrey')  # 右侧边框颜色
        plt.gca().spines['left'].set_color('darkgrey')  # 左侧边框颜色
        plt.gca().spines['bottom'].set_color('darkgrey')  # 底部边框颜色
        plt.gca().spines['top'].set_color('darkgrey')  # 顶部边框颜色
        plt.gca().spines['left'].set_linewidth(1.5)  # 左侧边框宽度
        plt.gca().spines['right'].set_linewidth(1.5)  # 右侧边框宽度
        plt.gca().spines['bottom'].set_linewidth(1.5)  # 底部边框宽度
        plt.gca().spines['top'].set_linewidth(1.5)  # 顶部边框宽度
        plt.tight_layout()  # 自动调整布局
        plt.xticks([])  # 隐藏x轴刻度
        plt.yticks([])  # 隐藏y轴刻度
        plt.axis('off')  # 关闭所有坐标轴
        
        # 保存可视化结果
        save_name = os.path.join(args.output_path, args.info, f'vis_prompt_keys_layer-{l_id}.png')
        plt.savefig(save_name)


def visual_prompts(model: ContinualModel, dataset: ContinualDataset,
          args: Namespace) -> None:
    """
    可视化ST-Prompt模型中不同任务的Prompt特征分布情况
    
    该函数加载训练好的Prompt，将每个Prompt分为key和value两部分，使用TSNE将高维特征降维到2D空间
    并绘制散点图，直观展示不同任务、不同部分Prompt的分布和差异。
    
    参数:
        model: ContinualModel - 持续学习模型实例
        dataset: ContinualDataset - 数据集实例
        args: Namespace - 命令行参数和配置
    """
    # 将模型移到指定设备并设置为评估模式
    model.net.to(model.device)
    model.eval()
    print(model.device)  # 打印当前使用的设备
    
    # 定义可视化使用的颜色和标记
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'purple', 'orange', 'brown', 'pink', 'gray', 'olive', 'cyan', 'lime']
    markers = ['s', 'o', '^', 'p', 'D', 'x', '*', 'v', 'P', '>', '<', '2', 'H', '+', 'X']
    results, results_mask_classes = [], []
    
    print(file=sys.stderr)
    start_time = time.time()  # 记录开始时间
    
    # 加载训练好的Prompt参数
    # model.load_model_from_file(dataset.N_TASKS-1)  # 加载完整模型（已注释）
    # model.load_ema_from_file(dataset.N_TASKS-1)  # 加载EMA权重（已注释）
    model.load_prompt_from_file(dataset.N_TASKS-1)  # 只加载Prompt参数  
      
    # 导入可视化所需库
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from matplotlib import rcParams
    import random
    # plt.scatter(6, 50, s=200, color="orange", marker="*")
    
    # 设置matplotlib配置
    config = {
    #"font.family":'serif',
    "font.size": 18,
    "mathtext.fontset":'stix',
    #"font.serif": ['SimSun'],
    }
    rcParams.update(config)
    plt.rcParams["font.family"] = "Times New Roman"  # 设置默认字体为Times New Roman
    
    # vis_num=200  # 可视化样本数量（已注释）
    # class_id=[1,2,3,4,5]  # 指定要可视化的类别（已注释）
    layers = [2, 3, 4]  # 要可视化的层索引列表
    
    # 遍历每个要可视化的层
    for l_id in layers:
        selected_feats_key = []  # 存储Prompt的key部分特征
        selected_feats_value = []  # 存储Prompt的value部分特征
        selected_labels = []  # 存储选择的标签
        domain_ids = []  # 存储领域/任务ID
        
        group_ids = []  # 存储组ID
        
        # 遍历所有任务
        for t in range(dataset.N_TASKS):
            # 提取当前任务的Prompt
            feats = model.pool.prompt_list[l_id][t*args.prompt_per_task:(t+1)*args.prompt_per_task]
            # print(feats)  # 打印特征（已注释）
            
            # 将每个Prompt分为key和value两部分
            feats_key = [x[:args.prompt_num//2] for x in feats]  # 前半部分作为key
            feats_value = [x[args.prompt_num//2:] for x in feats]  # 后半部分作为value
        
            # 将特征和领域ID添加到列表
            selected_feats_key.append(torch.cat(feats_key))  # 合并key部分并添加
            selected_feats_value.append(torch.cat(feats_value))  # 合并value部分并添加
            
            domain_ids.append(torch.ones(len(feats_key)*args.prompt_num//2)*t)  # 为当前任务的所有特征添加领域ID
            group_ids += [torch.ones(args.prompt_num//2)*t for t in range(len(feats_key))]  # 添加组ID
            # group_ids.append((torch.range(0, len(feats_key)-1).repeat(1,args.prompt_num//2)).view(len(feats_key)*args.prompt_num//2))  # 另一种组ID生成方式（已注释）
            # print(group_ids)  # 打印组ID（已注释）
        
        # 合并所有领域ID和组ID
        domain_ids = torch.cat(domain_ids).numpy().astype('int64')  # 转换为numpy数组
        group_ids = torch.cat(group_ids).numpy().astype('int64')  # 转换为numpy数组
        
        # 定义内部绘图函数
        def plot_prompt(selected_feats, domain_ids, group_ids, save_path):
            """
            绘制Prompt特征的TSNE可视化图
            
            参数:
                selected_feats: 要可视化的特征
                domain_ids: 领域/任务ID
                group_ids: 组ID
                save_path: 保存路径
            """
            # indices = torch.randperm(len(domain_ids))  # 随机打乱索引（已注释）
            # selected_feats=(torch.cat(selected_feats).detach().cpu()[indices]).numpy()  # 打乱特征（已注释）
            # domain_ids=domain_ids[indices].numpy().astype('int64')  # 打乱领域ID（已注释）
            # group_ids=group_ids[indices].numpy().astype('int64')  # 打乱组ID（已注释）
            
            # 转换特征为numpy数组
            selected_feats = torch.cat(selected_feats).detach().cpu().numpy()
            
            # 使用TSNE将高维特征降维到2D空间
            tsne_2D = TSNE(n_components=2, init='pca', random_state=0)  # 初始化TSNE模型
            feature_2D = tsne_2D.fit_transform(selected_feats)  # 执行降维
            
            # 归一化特征到[0, 1]范围
            x_min, x_max = np.min(feature_2D, 0), np.max(feature_2D, 0)
            feature_2D = (feature_2D - x_min) / (x_max - x_min)
            plt.cla()  # 清除当前图形
            
            # 随机打乱特征顺序以便更好地可视化
            unique_list = list(range(len(selected_feats)))
            random.shuffle(unique_list)
            
            # 绘制散点图
            for i in unique_list:
                if group_ids[i] >= len(markers):  # 确保组ID不超出标记列表范围
                    continue
                plt.scatter(
                        feature_2D[i, 0],  # x坐标
                        feature_2D[i, 1],  # y坐标
                        c=[colors[domain_ids[i]]],  # 颜色表示任务
                        edgecolors='black',  # 黑色边框
                        marker=markers[group_ids[i]],  # 标记表示组
                        linewidths=1.0,  # 边框宽度
                        s=20  # 散点大小
                )
        
       


            # 设置图形样式
            plt.gca().spines['right'].set_color('darkgrey')  # 右侧边框颜色
            plt.gca().spines['left'].set_color('darkgrey')  # 左侧边框颜色
            plt.gca().spines['bottom'].set_color('darkgrey')  # 底部边框颜色
            plt.gca().spines['top'].set_color('darkgrey')  # 顶部边框颜色
            plt.gca().spines['left'].set_linewidth(1.5)  # 左侧边框宽度
            plt.gca().spines['right'].set_linewidth(1.5)  # 右侧边框宽度
            plt.gca().spines['bottom'].set_linewidth(1.5)  # 底部边框宽度
            plt.gca().spines['top'].set_linewidth(1.5)  # 顶部边框宽度
            plt.tight_layout()  # 自动调整布局
            plt.xticks([])  # 去掉x轴
            plt.yticks([])  # 去掉y轴
            plt.axis('off')  # 关闭所有坐标轴
            
            plt.savefig(save_path)  # 保存图形
        
        # 绘制并保存Prompt的key部分可视化结果
        save_path_key = os.path.join(args.output_path, args.info, f'vis_prompt_keys_layer-{l_id}.png')
        plot_prompt(selected_feats_key, domain_ids, group_ids, save_path_key)
        
        # 绘制并保存Prompt的value部分可视化结果
        save_path_value = os.path.join(args.output_path, args.info, f'vis_prompt_valuess_layer-{l_id}.png')
        plot_prompt(selected_feats_value, domain_ids, group_ids, save_path_value)
