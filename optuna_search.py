"""Optuna 超参数搜索脚本

使用 Optuna 框架自动搜索最佳超参数组合。

使用方法:
    python optuna_search.py --task LL --config small --n_trials 20 --epochs_per_trial 30

#在预训练模型上继续训练
    CUDA_VISIBLE_DEVICES=4 nohup python optuna_search.py --task LL --config large --n_trials 20 --epochs_per_trial 20 --resume ../tmp/large.pth  --ema > ./nohup_logs/optuna_search_large_20.log 2>&1 &
    CUDA_VISIBLE_DEVICES=5 nohup python optuna_search.py --task LL --config large --n_trials 20 --epochs_per_trial 30 --resume ../tmp/large.pth  --ema > ./nohup_logs/optuna_search_large_30.log 2>&1 &
    CUDA_VISIBLE_DEVICES=6 nohup python optuna_search.py --task LL --config large --n_trials 20 --epochs_per_trial 50 --resume ../tmp/large.pth  --ema > ./nohup_logs/optuna_search_large_50.log 2>&1 &
    CUDA_VISIBLE_DEVICES=7 nohup python optuna_search.py --task LL --config large --n_trials 20 --epochs_per_trial 100 --resume ../tmp/large.pth  --ema > ./nohup_logs/optuna_search_large_100.log 2>&1 &

#从头训练
# 加载预训练权重large  
    CUDA_VISIBLE_DEVICES=5 nohup python optuna_search.py --task LL --config large --n_trials 20 --epochs_per_trial 30   --ema > ./optuna_nohup_logs/optuna_search_large_30_V2.log 2>&1 &
    CUDA_VISIBLE_DEVICES=6 nohup python optuna_search.py --task LL --config large --n_trials 20 --epochs_per_trial 50   --ema > ./optuna_nohup_logs/optuna_search_large_50_V2.log 2>&1 &
    CUDA_VISIBLE_DEVICES=7 nohup python optuna_search.py --task LL --config large --n_trials 20 --epochs_per_trial 100   --ema > ./optuna_nohup_logs/optuna_search_large_100_V2.log 2>&1 &
# 加载预训练权重small
    CUDA_VISIBLE_DEVICES=5 nohup python optuna_search.py --task LL --config small --n_trials 20 --epochs_per_trial 30   --ema > ./optuna_nohup_logs/optuna_search_small_30_V2.log 2>&1 &
    CUDA_VISIBLE_DEVICES=6 nohup python optuna_search.py --task LL --config small --n_trials 20 --epochs_per_trial 50   --ema > ./optuna_nohup_logs/optuna_search_small_50_V2.log 2>&1 &
    CUDA_VISIBLE_DEVICES=7 nohup python optuna_search.py --task LL --config small --n_trials 20 --epochs_per_trial 100   --ema > ./optuna_nohup_logs/optuna_search_small_100_V2.log 2>&1 &

搜索的参数:
    - lr: 学习率
    - weight_decay: 权重衰减
    - batch_size: 批次大小
    - warmup_epochs: warmup 轮数
"""

import os
import sys
import torch
import torch.backends.cudnn as cudnn
import yaml
import math
import optuna
from copy import deepcopy
from argparse import ArgumentParser
from datetime import datetime

from model.model import SingleLiteNetPlus
from loss import SigleLoss
from utils import train, val_one, netParams, poly_lr_scheduler
import BDD100K


class ModelEMA:
    """Exponential Moving Average (EMA) for model parameters"""
    def __init__(self, model, decay=0.9999, updates=0):
        self.ema = deepcopy(model).eval()
        self.updates = updates
        self.decay = lambda x: decay * (1 - math.exp(-x / 2000))
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        with torch.no_grad():
            self.updates += 1
            d = self.decay(self.updates)
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v *= d
                    v += (1. - d) * msd[k].detach()


def train_with_hyperparams(args, hyp, trial=None):
    """使用指定超参数训练模型并返回验证指标。
    
    Args:
        args: 命令行参数
        hyp: 超参数字典
        trial: Optuna trial 对象（用于早停）
    
    Returns:
        best_iou: 最佳验证 IoU
    """
    use_ema = args.ema
    cuda_available = torch.cuda.is_available()
    
    model = SingleLiteNetPlus(args)
    
    # 加载预训练权重（支持部分加载，兼容 TwinLiteNetPlus 权重）
    if args.resume and os.path.isfile(args.resume):
        checkpoint = torch.load(args.resume, map_location='cpu')
        # 支持两种格式：直接的 state_dict 或包含 'state_dict' 键的字典
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            pretrained_dict = checkpoint['state_dict']
        else:
            pretrained_dict = checkpoint
        
        # 获取当前模型的 state_dict
        model_dict = model.state_dict()
        
        # 过滤掉不匹配的权重（只加载 encoder 和 caam 部分）
        pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                          if k in model_dict and v.shape == model_dict[k].shape}
        
        # 更新模型权重
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        
        if len(pretrained_dict) > 0:
            print(f"  Loaded {len(pretrained_dict)}/{len(model_dict)} layers from pretrained weights")
    
    # 创建数据加载器
    trainLoader = torch.utils.data.DataLoader(
        BDD100K.DatasetOneTask(hyp, valid=False, task=args.task),
        batch_size=args.batch_size, shuffle=True, 
        num_workers=args.num_workers, pin_memory=True
    )
    
    valLoader = torch.utils.data.DataLoader(
        BDD100K.DatasetOneTask(hyp, valid=True, task=args.task),
        batch_size=args.batch_size, shuffle=False, 
        num_workers=args.num_workers, pin_memory=True
    )
    
    if cuda_available:
        args.onGPU = True
        model = model.cuda()
        cudnn.benchmark = True
    
    criteria = SigleLoss(hyp, task=args.task)
    lr = hyp['lr']
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr, betas=(hyp['momentum'], 0.999), 
        eps=hyp['eps'], weight_decay=hyp['weight_decay']
    )
    
    ema = ModelEMA(model) if use_ema else None
    scaler = torch.cuda.amp.GradScaler()
    
    best_iou = 0.0
    
    for epoch in range(args.max_epochs):
        # 学习率调度
        poly_lr_scheduler(args, hyp, optimizer, epoch)
        
        # 训练
        model.train()
        ema = train(args, trainLoader, model, criteria, optimizer, epoch, scaler, 
                   verbose=False, ema=ema if use_ema else None, writer=None)
        
        # 验证
        model.eval()
        segment_results, val_loss_results = val_one(
            valLoader, ema.ema if use_ema else model, args=args, criterion=criteria
        )
        
        val_iou = segment_results['iou']  # IoU
        val_miou = segment_results['miou']  # mIoU
        
        if val_iou > best_iou:
            best_iou = val_iou
        
        # Optuna 早停：如果当前 trial 明显不如其他 trial，提前终止
        if trial is not None:
            trial.report(val_iou, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        
        # 打印进度
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{args.max_epochs}: IoU={val_iou:.4f}, "
                  f"mIoU={val_miou:.4f}, Loss={val_loss_results[2]:.4f}")
    
    return best_iou


def objective(trial, args, base_hyp):
    """Optuna 目标函数：定义搜索空间并返回优化目标。
    
    Args:
        trial: Optuna trial 对象
        args: 命令行参数
        base_hyp: 基础超参数字典
    
    Returns:
        best_iou: 最佳验证 IoU（越大越好）
    """
    # 复制基础超参数
    hyp = base_hyp.copy()
    
    # ==================== 搜索空间定义 ====================
    
    # 1. Learning Rate (对数均匀分布)
    hyp['lr'] = trial.suggest_float('lr', 5e-5, 2e-4, log=True)
    
    # 2. Weight Decay (对数均匀分布)
    hyp['weight_decay'] = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    
    # 3. Batch Size (离散选择)
    args.batch_size = trial.suggest_categorical('batch_size', [4, 8, 16, 32])
    
    # 4. Warmup Epochs
    hyp['warmup_epochs'] = trial.suggest_int('warmup_epochs', 0, 3)
    
    # # 5. Tversky Loss alpha (用于车道线任务)
    # if args.task == "LL":
    #     hyp['alpha2'] = trial.suggest_float('alpha2', 0.5, 0.95)
    # else:
    #     hyp['alpha1'] = trial.suggest_float('alpha1', 0.5, 0.95)
    
    # ==================== 打印当前试验参数 ====================
    print(f"\n{'='*60}")
    print(f"Trial {trial.number + 1}")
    print(f"{'='*60}")
    print(f"Parameters:")
    print(f"  lr: {hyp['lr']:.6f}")
    print(f"  weight_decay: {hyp['weight_decay']:.6f}")
    print(f"  batch_size: {args.batch_size}")
    print(f"  warmup_epochs: {hyp['warmup_epochs']}")
    if args.task == "LL":
        print(f"  alpha2 (Tversky): {hyp['alpha2']:.4f}")
    else:
        print(f"  alpha1 (Tversky): {hyp['alpha1']:.4f}")
    print(f"{'='*60}")
    
    # 训练并返回最佳 IoU
    try:
        best_iou = train_with_hyperparams(args, hyp, trial)
        print(f"Trial {trial.number + 1} finished: Best IoU = {best_iou:.4f}")
        return best_iou
    except optuna.TrialPruned:
        print(f"Trial {trial.number + 1} pruned (early stopped)")
        raise
    except Exception as e:
        print(f"Trial {trial.number + 1} failed: {e}")
        return 0.0


def main():
    parser = ArgumentParser(description='Optuna Hyperparameter Search')
    parser.add_argument('--task', type=str, choices=["DA", "LL"], required=True,
                        help="DA for drivable area, LL for lane line")
    parser.add_argument('--config', default='small', 
                        help='Model configuration (nano/small/medium/large)')
    parser.add_argument('--hyp', type=str, default='./hyperparameters/twinlitev2_hyper.yaml',
                        help='Path to base hyperparameters YAML')
    parser.add_argument('--n_trials', type=int, default=20,
                        help='Number of Optuna trials')
    parser.add_argument('--epochs_per_trial', type=int, default=30,
                        help='Number of epochs per trial')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of data loading workers')
    parser.add_argument('--ema', action='store_true',
                        help='Use Exponential Moving Average')
    parser.add_argument('--study_name', type=str, default='',
                        help='Name for the Optuna study')
    parser.add_argument('--savedir', default='./optuna_results',
                        help='Directory to save results')
    parser.add_argument('--resume', type=str, default='',
                        help='Path to pretrained weights (e.g., ../tmp/small.pth)')
    
    args = parser.parse_args()
    args.max_epochs = args.epochs_per_trial
    args.verbose = False
    args.freeze_epochs = 0
    
    # 检查预训练权重
    if args.resume and os.path.isfile(args.resume):
        print(f"Will load pretrained weights from: {args.resume}")
    elif args.resume:
        print(f"Warning: Pretrained weights not found at {args.resume}, training from scratch")
    
    # 加载基础超参数
    with open(args.hyp, errors='ignore') as f:
        base_hyp = yaml.safe_load(f)
    
    # 创建保存目录
    os.makedirs(args.savedir, exist_ok=True)
    
    # 设置 study 名称
    if not args.study_name:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.study_name = f"{args.task}_{args.config}_{timestamp}"
    
    # 创建 Optuna study
    # 使用 SQLite 数据库保存搜索历史，方便中断后继续
    storage_path = os.path.join(args.savedir, f"{args.study_name}.db")
    study = optuna.create_study(
        study_name=args.study_name,
        storage=f"sqlite:///{storage_path}",
        direction='maximize',  # 最大化 IoU
        load_if_exists=True,   # 如果存在则继续
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    
    print(f"\n{'#'*60}")
    print(f"# Optuna Hyperparameter Search")
    print(f"{'#'*60}")
    print(f"Task: {args.task}")
    print(f"Model: {args.config}")
    print(f"Pretrained weights: {args.resume if args.resume else 'None (from scratch)'}")
    print(f"Trials: {args.n_trials}")
    print(f"Epochs per trial: {args.epochs_per_trial}")
    print(f"Study name: {args.study_name}")
    print(f"Results will be saved to: {args.savedir}")
    print(f"{'#'*60}\n")
    
    # 运行优化
    study.optimize(
        lambda trial: objective(trial, args, base_hyp),
        n_trials=args.n_trials,
        show_progress_bar=True
    )
    
    # 打印最佳结果
    print(f"\n{'#'*60}")
    print(f"# Search Completed!")
    print(f"{'#'*60}")
    print(f"Best trial: {study.best_trial.number + 1}")
    print(f"Best IoU: {study.best_value:.4f}")
    print(f"\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    # 保存最佳超参数到 YAML 文件
    best_hyp = base_hyp.copy()
    best_hyp.update(study.best_params)
    
    # 单独处理 batch_size（它不在 hyp 中）
    best_batch_size = study.best_params.get('batch_size', 16)
    
    best_hyp_path = os.path.join(args.savedir, f"best_hyp_{args.study_name}.yaml")
    with open(best_hyp_path, 'w') as f:
        yaml.dump(best_hyp, f, default_flow_style=False)
    
    print(f"\nBest hyperparameters saved to: {best_hyp_path}")
    print(f"Best batch_size: {best_batch_size}")
    
    # 保存完整的搜索报告
    report_path = os.path.join(args.savedir, f"report_{args.study_name}.txt")
    with open(report_path, 'w') as f:
        f.write(f"Optuna Hyperparameter Search Report\n")
        f.write(f"{'='*60}\n")
        f.write(f"Task: {args.task}\n")
        f.write(f"Model: {args.config}\n")
        f.write(f"Total trials: {len(study.trials)}\n")
        f.write(f"Best trial: {study.best_trial.number + 1}\n")
        f.write(f"Best IoU: {study.best_value:.4f}\n")
        f.write(f"\nBest hyperparameters:\n")
        for key, value in study.best_params.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"\n{'='*60}\n")
        f.write(f"All trials:\n")
        for trial in study.trials:
            status = "COMPLETE" if trial.state == optuna.trial.TrialState.COMPLETE else "PRUNED"
            value = f"{trial.value:.4f}" if trial.value is not None else "N/A"
            f.write(f"  Trial {trial.number + 1}: IoU={value} ({status})\n")
            for key, val in trial.params.items():
                f.write(f"    {key}: {val}\n")
    
    print(f"Full report saved to: {report_path}")
    
    # 打印使用最佳参数的训练命令
    print(f"\n{'#'*60}")
    print(f"# To train with best parameters, run:")
    print(f"{'#'*60}")
    print(f"python train_singletask.py \\")
    print(f"    --task {args.task} \\")
    print(f"    --config {args.config} \\")
    print(f"    --batch_size {best_batch_size} \\")
    print(f"    --max_epochs 100 \\")
    print(f"    --hyp {best_hyp_path} \\")
    print(f"    --ema \\")
    print(f"    --verbose")


if __name__ == '__main__':
    main()
