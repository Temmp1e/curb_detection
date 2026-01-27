import os
import torch
import torch.optim.lr_scheduler
import torch.backends.cudnn as cudnn
import yaml
import math
from copy import deepcopy
from argparse import ArgumentParser
from torch.utils.tensorboard import SummaryWriter

from model.model import SingleLiteNetPlus
from loss import SigleLoss
from utils import (train, val_one, netParams, save_checkpoint, poly_lr_scheduler,
                   get_visualization_samples, visualize_to_tensorboard)
import BDD100K

'''
CUDA_VISIBLE_DEVICES=4 nohup python train_singletask.py \
    --task LL \
    --resume ../tmp/small.pth \
    --config small \
    --batch_size 16 \
    --max_epochs 100 \
    --num_workers 12 \
    --savedir ./checkpoints/checkpoints_curb_small_v3 \
    --hyp ./hyperparameters/twinlitev2_hyper.yaml \
    --ema \
    --warmup_epochs 0 \
    --verbose > ./nohup_logs/train_small_v3.log 2>&1 &

large:
CUDA_VISIBLE_DEVICES=4 nohup python train_singletask.py \
    --task LL \
    --resume ../tmp/large.pth \
    --config large \
    --batch_size 16 \
    --max_epochs 100 \
    --num_workers 12 \
    --savedir ./checkpoints/checkpoints_curb_large_constant_lr_v3 \
    --hyp ./hyperparameters/twinlitev2_hyper.yaml \
    --constant_lr True \
    --ema \
    --verbose > ./nohup_logs/train_large_constant_lr_v3.log 2>&1 &
'''

class ModelEMA:
    """Exponential Moving Average (EMA) for model parameters"""
    def __init__(self, model, decay=0.9999, updates=0):
        self.ema = deepcopy(model).eval()
        self.updates = updates
        self.decay = lambda x: decay * (1 - math.exp(-x / 2000))  # Exponential decay ramp
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        """Update EMA model parameters"""
        with torch.no_grad():
            self.updates += 1
            d = self.decay(self.updates)
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v *= d
                    v += (1. - d) * msd[k].detach()

def train_net(args, hyp):
    """Train the neural network model with given arguments and hyperparameters"""
    use_ema = args.ema
    cuda_available = torch.cuda.is_available()
    num_gpus = torch.cuda.device_count()
    
    model = SingleLiteNetPlus(args)
    # if num_gpus > 1:
    #     model = torch.nn.DataParallel(model)
    
    # 冻结 backbone (encoder) 策略
    # freeze_epochs: 0=不冻结, -1=永久冻结, >0=冻结指定epoch数后解冻
    backbone_frozen = False
    if args.freeze_epochs != 0:
        for param in model.encoder.parameters():
            param.requires_grad = False
        backbone_frozen = True
        if args.freeze_epochs == -1:
            print('Backbone (encoder) is frozen permanently.')
        else:
            print(f'Backbone (encoder) is frozen for first {args.freeze_epochs} epochs.')
    
    os.makedirs(args.savedir, exist_ok=True)  # Ensure save directory exists
    
    # Initialize TensorBoard writer for training visualization
    # If run_name is provided, use it as subdirectory for easier comparison
    if args.run_name:
        tensorboard_dir = os.path.join(args.savedir, 'tensorboard', args.run_name)
    else:
        tensorboard_dir = os.path.join(args.savedir, 'tensorboard')
    writer = SummaryWriter(log_dir=tensorboard_dir)
    print(f'TensorBoard logs will be saved to: {tensorboard_dir}')
    
    trainLoader = torch.utils.data.DataLoader(
        BDD100K.DatasetOneTask(hyp, valid=False,task=args.task),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    
    valLoader = torch.utils.data.DataLoader(
        BDD100K.DatasetOneTask(hyp, valid=True,task=args.task),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    
    if cuda_available:
        args.onGPU = True
        model = model.cuda()
        cudnn.benchmark = True
    
    total_params = netParams(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total network parameters: {total_params}')
    print(f'Trainable parameters: {trainable_params}')
    
    criteria = SigleLoss(hyp,task=args.task)
    start_epoch = 0
    lr = hyp['lr']
    # 只优化 requires_grad=True 的参数
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, betas=(hyp['momentum'], 0.999), eps=hyp['eps'], 
        weight_decay=hyp['weight_decay']
    )
    
    ema = ModelEMA(model) if use_ema else None
    
    # Resume training from checkpoint
    if args.resume and os.path.isfile(args.resume):
        if args.resume.endswith(".tar"):
            # 完整 checkpoint：恢复训练状态（epoch, optimizer 等）
            print(f"=> Loading full checkpoint '{args.resume}'")
            checkpoint = torch.load(args.resume)
            start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            if use_ema:
                ema.ema.load_state_dict(checkpoint['ema_state_dict'])
                ema.updates = checkpoint['updates']
            optimizer.load_state_dict(checkpoint['optimizer'])
            print(f"=> Loaded checkpoint '{args.resume}' (epoch {checkpoint['epoch']})")
        elif args.resume.endswith(".pth"):
            # 预训练权重：部分加载（支持 TwinLiteNetPlus -> SingleLiteNetPlus）
            print(f"=> Loading pretrained weights '{args.resume}'")
            checkpoint = torch.load(args.resume, map_location='cpu')
            # 处理不同格式的 checkpoint
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                pretrained_dict = checkpoint['state_dict']
            else:
                pretrained_dict = checkpoint
            
            model_dict = model.state_dict()
            # 只加载形状匹配的层
            pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                              if k in model_dict and v.shape == model_dict[k].shape}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            print(f"=> Loaded {len(pretrained_dict)}/{len(model_dict)} layers from pretrained weights")
            
            # 同步到 EMA 模型
            if use_ema and ema is not None:
                ema.ema.load_state_dict(model.state_dict())
                print("=> EMA model synchronized with pretrained weights")
        else:
            print(f"=> Unsupported checkpoint format: '{args.resume}'")
    
    scaler = torch.cuda.amp.GradScaler()
    
    for epoch in range(start_epoch, args.max_epochs):
        # 检查是否需要解冻 backbone (freeze_epochs > 0 时才会解冻)
        if backbone_frozen and args.freeze_epochs > 0 and epoch >= args.freeze_epochs:
            for param in model.encoder.parameters():
                param.requires_grad = True
            backbone_frozen = False
            # 重建优化器以包含所有参数
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=hyp['lr'], betas=(hyp['momentum'], 0.999), 
                eps=hyp['eps'], weight_decay=hyp['weight_decay']
            )
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f'Backbone (encoder) is now unfrozen at epoch {epoch}.')
            print(f'Trainable parameters: {trainable_params}')
        
        model_file_name = os.path.join(args.savedir, f'model_{epoch}.pth')
        poly_lr_scheduler(args, hyp, optimizer, epoch)
        for param_group in optimizer.param_groups:
            lr = param_group['lr']
        print(f"Learning rate: {lr}")
        
        # Log learning rate to TensorBoard
        writer.add_scalar('LearningRate', lr, epoch)
        
        model.train()
        ema = train(args, trainLoader, model, criteria, optimizer, epoch, scaler, 
                   args.verbose, ema if use_ema else None, writer=writer)
        
        model.eval()
        segment_results, val_loss_results = val_one(
            valLoader, ema.ema if use_ema else model, args=args, criterion=criteria
        )
        
        # Log validation metrics to TensorBoard
        if args.task == "DA":
            print(f"Driving Area Segment: mIOU({segment_results['miou']:.3f})")
        else:
            print(f"Lane Line Segment: Acc({segment_results['accuracy']:.3f}) "
                  f"IoU({segment_results['iou']:.3f}) Dice({segment_results['dice']:.3f})")
        
        # Log all metrics to TensorBoard
        writer.add_scalar('Val/Accuracy', segment_results['accuracy'], epoch)
        writer.add_scalar('Val/IoU', segment_results['iou'], epoch)
        writer.add_scalar('Val/mIoU', segment_results['miou'], epoch)
        writer.add_scalar('Val/Precision', segment_results['precision'], epoch)
        writer.add_scalar('Val/Recall', segment_results['recall'], epoch)
        writer.add_scalar('Val/Dice', segment_results['dice'], epoch)
        
        # Log validation loss to TensorBoard
        print(f"Val Loss: TverskyLoss({val_loss_results[0]:.4f}) FocalLoss({val_loss_results[1]:.4f}) TotalLoss({val_loss_results[2]:.4f})")
        writer.add_scalar('Val/TverskyLoss', val_loss_results[0], epoch)
        writer.add_scalar('Val/FocalLoss', val_loss_results[1], epoch)
        writer.add_scalar('Val/TotalLoss', val_loss_results[2], epoch)
        
        # Visualize validation predictions to TensorBoard
        if args.num_vis > 0:
            eval_model = ema.ema if use_ema else model
            images, targets, predictions = get_visualization_samples(
                valLoader, eval_model, num_samples=args.num_vis, device='cuda'
            )
            if images is not None:
                visualize_to_tensorboard(
                    writer, images, targets, predictions, epoch,
                    num_samples=args.num_vis, tag_prefix='Val'
                )
        
        torch.save(ema.ema.state_dict(), model_file_name) if use_ema else torch.save(model.state_dict(), model_file_name)
        
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'ema_state_dict': ema.ema.state_dict() if use_ema else None,
            'updates': ema.updates if use_ema else None,
            'optimizer': optimizer.state_dict(),
            'lr': lr
        }, os.path.join(args.savedir, 'checkpoint.pth.tar'))
    
    # Close TensorBoard writer
    writer.close()
    print('Training completed. TensorBoard logs saved.')

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--max_epochs', type=int, default=100, help='Max number of epochs')
    parser.add_argument('--num_workers', type=int, default=12, help='Number of parallel threads')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--savedir', default='./testv3', help='Directory to save the results')
    parser.add_argument('--task', type=str, choices=["DA", "LL"], default=None, help="DA for drivable area, LL for lane line")
    parser.add_argument('--hyp', type=str, default='./hyperparameters/twinlitev2_hyper.yaml', help='Path to hyperparameters YAML')
    parser.add_argument('--resume', type=str, default='', help='Resume training from a checkpoint')
    parser.add_argument('--config', default='nano', help='Model configuration')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    parser.add_argument('--ema', action='store_true', help='Use Exponential Moving Average (EMA)')
    parser.add_argument('--run_name', type=str, default='', help='Name for this training run (for TensorBoard)')
    parser.add_argument('--freeze_epochs', type=int, default=0, 
                        help='Number of epochs to freeze backbone. 0=no freeze, -1=freeze forever')
    parser.add_argument('--num_vis', type=int, default=4,
                        help='Number of validation images to visualize in TensorBoard (default: 4, 0 to disable)')
    args = parser.parse_args()
    
    with open(args.hyp, errors='ignore') as f:
        hyp = yaml.safe_load(f)  # Load hyperparameters
    
    train_net(args, hyp.copy())
