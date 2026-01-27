
import torch
import numpy as np
from IOUEval import SegmentationMetric
import logging
import logging.config
from tqdm import tqdm
import os
import torch.nn as nn
from const import *
import yaml
import matplotlib
import matplotlib.pyplot as plt
import cv2


LOGGING_NAME="custom"
def set_logging(name=LOGGING_NAME, verbose=True):
    # sets up logging for the given name
    rank = int(os.getenv('RANK', -1))  # rank in world for Multi-GPU trainings
    level = logging.INFO if verbose and rank in {-1, 0} else logging.ERROR
    logging.config.dictConfig({
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            name: {
                'format': '%(message)s'}},
        'handlers': {
            name: {
                'class': 'logging.StreamHandler',
                'formatter': name,
                'level': level,}},
        'loggers': {
            name: {
                'level': level,
                'handlers': [name],
                'propagate': False,}}})
set_logging(LOGGING_NAME)  # run before defining LOGGER
LOGGER = logging.getLogger(LOGGING_NAME)  # define globally (used in train.py, val.py, detect.py, etc.)

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0

def poly_lr_scheduler(args, hyp, optimizer, epoch, power=1.5):
    """带有 warmup 的多项式学习率调度器。
    
    Args:
        args: 训练参数，包含 max_epochs
        hyp: 超参数字典，包含 lr 和可选的 warmup_epochs, constant_lr
        optimizer: 优化器
        epoch: 当前 epoch
        power: 多项式衰减的幂次，默认 1.5
    
    Returns:
        lr: 当前学习率
    
    配置说明:
        constant_lr: True=恒定学习率, False=使用调度器（默认）
        warmup_epochs: warmup 的 epoch 数（constant_lr=True 时忽略）
    """
    # 恒定学习率模式
    if hyp.get('constant_lr', False):
        lr = hyp['lr']
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        return lr
    
    warmup_epochs = hyp.get('warmup_epochs', 0)
    
    if epoch < warmup_epochs:
        # Warmup 阶段：线性增加学习率
        lr = hyp['lr'] * (epoch + 1) / warmup_epochs
    else:
        # Poly 衰减阶段
        effective_epoch = epoch - warmup_epochs
        effective_max_epochs = args.max_epochs - warmup_epochs
        lr = hyp['lr'] * (1 - effective_epoch / effective_max_epochs) ** power
    
    lr = round(lr, 8)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def train(args, train_loader, model, criterion, optimizer, epoch, scaler, 
          verbose=False, ema=None, writer=None):
    """Train the model for one epoch.
    
    Args:
        args: Training arguments
        train_loader: DataLoader for training data
        model: Neural network model
        criterion: Loss function
        optimizer: Optimizer
        epoch: Current epoch number
        scaler: GradScaler for mixed precision training
        verbose: Whether to show progress bar
        ema: Exponential Moving Average model (optional)
        writer: TensorBoard SummaryWriter for logging (optional)
    
    Returns:
        ema: Updated EMA model if provided, otherwise None
    """
    model.train()
    print("epoch: ", epoch)
    total_batches = len(train_loader)
    pbar = enumerate(train_loader)
    if verbose:
        LOGGER.info(('\n' + '%13s' * 4) % ('Epoch','TverskyLoss','FocalLoss' ,'TotalLoss'))
        pbar = tqdm(pbar, total=total_batches, bar_format='{l_bar}{bar:10}{r_bar}')
    
    for i, (_,input, target) in pbar:
        optimizer.zero_grad()
        if args.onGPU == True:
            input = input.cuda().float() / 255.0        
        output = model(input)
        with torch.cuda.amp.autocast():
            focal_loss,tversky_loss,loss = criterion(output,target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)
        
        # Log batch-level metrics to TensorBoard
        if writer is not None:
            global_step = epoch * total_batches + i
            writer.add_scalar('Train/TverskyLoss', tversky_loss, global_step)
            writer.add_scalar('Train/FocalLoss', focal_loss, global_step)
            writer.add_scalar('Train/TotalLoss', loss.item(), global_step)
        
        if verbose:
            pbar.set_description(('%13s' * 1 + '%13.4g' * 3) %
                                     (f'{epoch}/{300 - 1}', tversky_loss, focal_loss, loss.item()))
    return ema if ema is not None else None




@torch.no_grad()
def val(val_loader = None, model = None, half = False, args=None):

    model.eval()

    DA=SegmentationMetric(2)
    LL=SegmentationMetric(2)

    da_acc_seg = AverageMeter()
    da_IoU_seg = AverageMeter()
    da_mIoU_seg = AverageMeter()

    ll_acc_seg = AverageMeter()
    ll_IoU_seg = AverageMeter()
    ll_mIoU_seg = AverageMeter()

    total_batches = len(val_loader)
    pbar = enumerate(val_loader)
    if args.verbose:
        pbar = tqdm(pbar, total=total_batches)
    for i, (_,input, target) in pbar:
        input = input.cuda().half() / 255.0 if half else input.cuda().float() / 255.0
        
        input_var = input
        target_var = target

        # run the mdoel
        with torch.no_grad():
            output = model(input_var)

        ###-------------Drivable Segmetation--------------
        out_da = output[0]
        target_da = target[0]

        _,da_predict = torch.max(out_da, 1)
        da_predict = da_predict[:,12:-12]
        _,da_gt=torch.max(target_da, 1)

        DA.reset()
        DA.addBatch(da_predict.cpu(), da_gt.cpu())

        da_acc = DA.pixelAccuracy()
        da_IoU = DA.IntersectionOverUnion()
        da_mIoU = DA.meanIntersectionOverUnion()

        da_acc_seg.update(da_acc,input.size(0))
        da_IoU_seg.update(da_IoU,input.size(0))
        da_mIoU_seg.update(da_mIoU,input.size(0))
        ###-------------Drivable Segmetation--------------

        ###-------------Lane Segmetation-----------------
        out_ll = output[1]
        target_ll = target[1]


        _,ll_predict=torch.max(out_ll, 1)
        ll_predict = ll_predict[:,12:-12]
        _,ll_gt=torch.max(target_ll, 1)
        
        LL.reset()
        LL.addBatch(ll_predict.cpu(), ll_gt.cpu())

        ll_acc = LL.lineAccuracy()
        ll_IoU = LL.IntersectionOverUnion()
        ll_mIoU = LL.meanIntersectionOverUnion()

        ll_acc_seg.update(ll_acc,input.size(0))
        ll_IoU_seg.update(ll_IoU,input.size(0))
        ll_mIoU_seg.update(ll_mIoU,input.size(0))
        ###-------------Lane Segmetation-----------------

    da_segment_result = (da_acc_seg.avg,da_IoU_seg.avg,da_mIoU_seg.avg)
    ll_segment_result = (ll_acc_seg.avg,ll_IoU_seg.avg,ll_mIoU_seg.avg)
    
    return da_segment_result,ll_segment_result


@torch.no_grad()
def val_one(val_loader=None, model=None, half=False, args=None, criterion=None):
    """验证模型并计算指标和 loss。
    
    Args:
        val_loader: 验证数据加载器
        model: 模型
        half: 是否使用半精度
        args: 参数
        criterion: 损失函数（可选，用于计算验证 loss）
    
    Returns:
        segment_result: dict containing metrics:
            - accuracy: Balanced accuracy (Sensitivity + Specificity) / 2
            - iou: Foreground IoU
            - miou: Mean IoU (background + foreground)
            - precision: TP / (TP + FP)
            - recall: TP / (TP + FN)
            - dice: Dice coefficient / F1 score
        loss_result: (tversky_loss, focal_loss, total_loss) 或 None
    """
    model.eval()

    RE = SegmentationMetric(2)

    acc_seg = AverageMeter()
    IoU_seg = AverageMeter()
    mIoU_seg = AverageMeter()
    precision_seg = AverageMeter()
    recall_seg = AverageMeter()
    dice_seg = AverageMeter()
    
    # Loss meters
    tversky_loss_meter = AverageMeter()
    focal_loss_meter = AverageMeter()
    total_loss_meter = AverageMeter()

    total_batches = len(val_loader)
    pbar = enumerate(val_loader)
    if args.verbose:
        pbar = tqdm(pbar, total=total_batches)
    for i, (_, input, target) in pbar:
        input = input.cuda().half() / 255.0 if half else input.cuda().float() / 255.0

        # run the model
        with torch.no_grad():
            output = model(input)
            
            # 计算验证 loss
            if criterion is not None:
                focal_loss, tversky_loss, loss = criterion(output, target)
                tversky_loss_meter.update(tversky_loss, input.size(0))
                focal_loss_meter.update(focal_loss, input.size(0))
                total_loss_meter.update(loss.item(), input.size(0))

        _, predict = torch.max(output, 1)
        predict = predict[:, 12:-12]
        _, gt = torch.max(target, 1)
        
        RE.reset()
        RE.addBatch(predict.cpu(), gt.cpu())

        acc = RE.lineAccuracy()
        IoU = RE.IntersectionOverUnion()
        mIoU = RE.meanIntersectionOverUnion()
        precision = RE.precision()
        recall = RE.recall()
        dice = RE.dice()

        acc_seg.update(acc, input.size(0))
        IoU_seg.update(IoU, input.size(0))
        mIoU_seg.update(mIoU, input.size(0))
        precision_seg.update(precision, input.size(0))
        recall_seg.update(recall, input.size(0))
        dice_seg.update(dice, input.size(0))

    segment_result = {
        'accuracy': acc_seg.avg,
        'iou': IoU_seg.avg,
        'miou': mIoU_seg.avg,
        'precision': precision_seg.avg,
        'recall': recall_seg.avg,
        'dice': dice_seg.avg,
    }
    
    # 返回 loss 结果（如果计算了的话）
    if criterion is not None:
        loss_result = (tversky_loss_meter.avg, focal_loss_meter.avg, total_loss_meter.avg)
        return segment_result, loss_result
    
    return segment_result


def save_checkpoint(state, filenameCheckpoint='checkpoint.pth.tar'):
    torch.save(state, filenameCheckpoint)

def netParams(model):
    return np.sum([np.prod(parameter.size()) for parameter in model.parameters()])


def create_visualization_grid(images, targets, predictions, num_samples=4):
    """Create a visualization grid with original image, GT mask, and prediction.
    
    Creates a side-by-side comparison grid: [Original | GT Overlay | Prediction Overlay]
    
    Args:
        images: Tensor of shape (N, C, H_img, W), values in [0, 255], RGB format
                H_img is typically 384
        targets: Tensor of shape (N, 2, H_mask, W), binary segmentation masks
                H_mask is typically 360
        predictions: Tensor of shape (N, 2, H_pred, W), model output logits
                H_pred is typically 384 (same as image)
        num_samples: Number of samples to visualize (default: 4)
    
    Returns:
        Numpy array of shape (H_grid, W_grid, 3) containing the visualization grid,
        or None if no valid samples
    """
    batch_size = images.shape[0]
    num_samples = min(num_samples, batch_size)
    
    if num_samples == 0:
        return None
    
    # Color for overlay (green for segmentation)
    overlay_color = np.array([0, 255, 0], dtype=np.uint8)  # Green
    alpha = 0.5  # Overlay transparency
    
    visualization_rows = []
    
    # Get dimensions
    img_h = images.shape[2]   # 384
    mask_h = targets.shape[2]  # 360
    pred_h = predictions.shape[2]  # 384
    
    # Calculate padding for cropping image and prediction to match mask height
    img_pad_top = (img_h - mask_h) // 2  # 12
    pred_pad_top = (pred_h - mask_h) // 2  # 12
    
    for i in range(num_samples):
        # Get original image: (C, H, W) -> (H, W, C), convert to uint8
        img = images[i].cpu().numpy()
        img = np.transpose(img, (1, 2, 0)).astype(np.uint8)  # (H, W, C), RGB
        
        # Crop image to match mask height (remove top and bottom padding)
        img_cropped = img[img_pad_top:img_pad_top + mask_h, :, :]
        
        # Get GT mask: use channel 1 (foreground)
        gt_mask = targets[i, 1].cpu().numpy()  # (H_mask, W)
        gt_mask = (gt_mask > 0.5).astype(np.uint8)
        
        # Get prediction mask: argmax over channels, then crop to match mask height
        pred_logits = predictions[i].cpu()
        pred_full = torch.argmax(pred_logits, dim=0).numpy().astype(np.uint8)  # (H_pred, W)
        pred_mask = pred_full[pred_pad_top:pred_pad_top + mask_h, :]  # (H_mask, W)
        
        # Create overlay images
        img_with_gt = _create_overlay(img_cropped.copy(), gt_mask, overlay_color, alpha)
        img_with_pred = _create_overlay(img_cropped.copy(), pred_mask, overlay_color, alpha)
        
        # Concatenate horizontally: [Original | GT | Prediction]
        row = np.concatenate([img_cropped, img_with_gt, img_with_pred], axis=1)
        visualization_rows.append(row)
    
    # Stack all rows vertically
    grid = np.concatenate(visualization_rows, axis=0)
    
    return grid


def _create_overlay(image, mask, color, alpha=0.5):
    """Create an overlay of mask on image.
    
    Args:
        image: Numpy array of shape (H, W, 3), RGB format
        mask: Numpy array of shape (H, W), binary mask (0 or 1)
        color: Numpy array of shape (3,), RGB color for overlay
        alpha: Transparency of overlay (0-1)
    
    Returns:
        Numpy array of shape (H, W, 3) with overlay applied
    """
    overlay = image.copy()
    mask_indices = mask > 0
    
    # Apply colored overlay where mask is positive
    for c in range(3):
        overlay[:, :, c] = np.where(
            mask_indices,
            (1 - alpha) * image[:, :, c] + alpha * color[c],
            image[:, :, c]
        )
    
    return overlay.astype(np.uint8)


def visualize_to_tensorboard(writer, images, targets, predictions, epoch, 
                              num_samples=4, tag_prefix='Val'):
    """Log visualization grid to TensorBoard.
    
    Args:
        writer: TensorBoard SummaryWriter
        images: Tensor of shape (N, C, H, W), values in [0, 255]
        targets: Tensor of shape (N, 2, H, W), binary segmentation masks
        predictions: Tensor of shape (N, 2, H, W), model output logits
        epoch: Current epoch number (used as global step)
        num_samples: Number of samples to visualize (default: 4)
        tag_prefix: Prefix for TensorBoard tag (default: 'Val')
    """
    grid = create_visualization_grid(images, targets, predictions, num_samples)
    
    if grid is not None:
        # Convert to TensorBoard format: (H, W, C) -> (C, H, W)
        grid_tensor = torch.from_numpy(grid).permute(2, 0, 1)
        writer.add_image(f'{tag_prefix}/Predictions', grid_tensor, epoch)


@torch.no_grad()
def get_visualization_samples(val_loader, model, num_samples=4, device='cuda'):
    """Get visualization samples from validation loader.
    
    Extracts a fixed number of samples from the beginning of validation set
    for consistent visualization across epochs.
    
    Args:
        val_loader: Validation DataLoader
        model: Neural network model (in eval mode)
        num_samples: Number of samples to get (default: 4)
        device: Device for inference (default: 'cuda')
    
    Returns:
        Tuple of (images, targets, predictions) tensors
    """
    model.eval()
    
    images_list = []
    targets_list = []
    predictions_list = []
    
    collected = 0
    for _, input_batch, target_batch in val_loader:
        batch_size = input_batch.shape[0]
        needed = num_samples - collected
        
        if needed <= 0:
            break
        
        # Take only what we need from this batch
        take = min(batch_size, needed)
        
        input_tensor = input_batch[:take].to(device).float() / 255.0
        
        with torch.no_grad():
            output = model(input_tensor)
        
        # Store original images (before normalization) for visualization
        images_list.append(input_batch[:take])
        targets_list.append(target_batch[:take])
        predictions_list.append(output[:take].cpu())
        
        collected += take
    
    if collected == 0:
        return None, None, None
    
    images = torch.cat(images_list, dim=0)
    targets = torch.cat(targets_list, dim=0)
    predictions = torch.cat(predictions_list, dim=0)
    
    return images, targets, predictions