"""Single-task model validation script.

This script evaluates a single-task TwinLiteNetPlus model on the validation set.
It supports both Drivable Area (DA) and Lane Line (LL) segmentation tasks.

Usage:
    # Single checkpoint validation
    python val_singletask.py \
        --weight ./checkpoints/checkpoints_curb_large_v3/model_99.pth \
        --config large \
        --task LL \
        --verbose

    # Single checkpoint with TensorBoard visualization
    python val_singletask.py \
        --weight ./checkpoints/checkpoints_curb_large_v3/model_50.pth \
        --config large \
        --task LL \
        --tensorboard_dir ./checkpoints/checkpoints_curb_large_v3/tensorboard \
        --epoch 50 \
        --num_vis 4

    # Batch mode: process all checkpoints in a directory
    python val_singletask.py \
        --checkpoint_dir ./checkpoints/checkpoints_curb_large_v3 \
        --config large \
        --task LL \
        --num_vis 4 \
        --batch_all

    #visualize single checkpoint
    python val_singletask.py \
        --checkpoint_dir ./checkpoints/checkpoints_curb_large_freeze_50 \
        --config large \
        --task LL \
        --num_vis 4 \
        --batch_all
    
    CUDA_VISIBLE_DEVICES=6 python val_singletask.py \
        --checkpoint_dir ./checkpoints/checkpoints_curb_large_freeze_100 \
        --config large \
        --task LL \
        --num_vis 8 \
        --batch_all

    # 新指标计算
    CUDA_VISIBLE_DEVICES=5 python val_singletask.py \
    --checkpoint_dir ./checkpoints/checkpoints_curb_large_freeze_0 \
    --config large \
    --task LL \
    --num_vis 8 \
    --batch_all

    CUDA_VISIBLE_DEVICES=6 python val_singletask.py \
    --checkpoint_dir ./checkpoints/checkpoints_curb_large_freeze_50 \
    --config large \
    --task LL \
    --num_vis 8 \
    --batch_all

    CUDA_VISIBLE_DEVICES=7 python val_singletask.py \
    --checkpoint_dir ./checkpoints/checkpoints_curb_large_freeze_100 \
    --config large \
    --task LL \
    --num_vis 8 \
    --batch_all
"""

import os
import re
import torch
import torch.backends.cudnn as cudnn
import yaml
from argparse import ArgumentParser
from torch.utils.tensorboard import SummaryWriter

from model.model import SingleLiteNetPlus
from utils import (val_one, netParams, get_visualization_samples, 
                   visualize_to_tensorboard)
import BDD100K


def validation(args, writer=None, epoch=None):
    """Perform model validation on single-task segmentation.
    
    Args:
        args: Parsed command-line arguments containing:
            - weight: Path to model weights
            - config: Model configuration (nano/small/medium/large)
            - task: Task type (DA for drivable area, LL for lane line)
            - batch_size: Batch size for validation
            - num_workers: Number of data loading workers
            - hyp: Path to hyperparameters YAML file
            - half: Whether to use half precision
            - verbose: Whether to show progress bar
            - num_vis: Number of images to visualize
        writer: TensorBoard SummaryWriter (optional)
        epoch: Epoch number for TensorBoard logging (optional)
    
    Returns:
        segment_results: Dict containing metrics:
            - accuracy, iou, miou, precision, recall, dice
    """
    # Initialize single-task model
    model = SingleLiteNetPlus(args)
    
    cuda_available = torch.cuda.is_available()
    device = 'cuda' if cuda_available else 'cpu'
    if cuda_available:
        model = model.cuda()
        cudnn.benchmark = True
    
    # Load hyperparameters from YAML file
    with open(args.hyp, errors='ignore') as f:
        hyp = yaml.safe_load(f)
    
    # Create validation data loader for single task
    val_loader = torch.utils.data.DataLoader(
        BDD100K.DatasetOneTask(hyp, valid=True, task=args.task),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Print model parameter count
    total_params = netParams(model)
    print(f'Model configuration: {args.config}')
    print(f'Task: {args.task} ({"Drivable Area" if args.task == "DA" else "Lane Line/Curb"})')
    print(f'Total network parameters: {total_params}')
    print(f'Validation samples: {len(val_loader.dataset)}')
    print('-' * 50)
    
    # Load pretrained weights
    print(f'Loading weights from: {args.weight}')
    model.load_state_dict(torch.load(args.weight))
    model.eval()
    
    # Perform validation
    segment_results = val_one(val_loader, model, half=args.half, args=args)
    
    # Print results
    print('-' * 50)
    print('Validation Results:')
    if args.task == "DA":
        print(f"  Drivable Area Segmentation:")
    else:
        print(f"  Lane Line/Curb Segmentation:")
    print(f"    Accuracy:  {segment_results['accuracy']:.4f}")
    print(f"    IoU:       {segment_results['iou']:.4f}")
    print(f"    mIoU:      {segment_results['miou']:.4f}")
    print(f"    Precision: {segment_results['precision']:.4f}")
    print(f"    Recall:    {segment_results['recall']:.4f}")
    print(f"    Dice/F1:   {segment_results['dice']:.4f}")
    print('-' * 50)
    
    # TensorBoard visualization
    if writer is not None and epoch is not None and args.num_vis > 0:
        images, targets, predictions = get_visualization_samples(
            val_loader, model, num_samples=args.num_vis, device=device
        )
        if images is not None:
            visualize_to_tensorboard(
                writer, images, targets, predictions, epoch,
                num_samples=args.num_vis, tag_prefix='Val'
            )
            print(f'Visualization saved to TensorBoard (epoch {epoch})')
    
    return segment_results


def extract_epoch_from_filename(filename):
    """Extract epoch number from checkpoint filename.
    
    Args:
        filename: Checkpoint filename (e.g., 'model_50.pth')
    
    Returns:
        Epoch number as integer, or None if not found
    """
    match = re.search(r'model_(\d+)\.pth', filename)
    if match:
        return int(match.group(1))
    return None


def batch_validation(args):
    """Batch validation for all checkpoints in a directory.
    
    Args:
        args: Parsed command-line arguments containing:
            - checkpoint_dir: Directory containing checkpoint files
            - config: Model configuration
            - task: Task type
            - Other validation parameters
    """
    checkpoint_dir = args.checkpoint_dir
    
    # Find all model_*.pth files
    checkpoint_files = []
    for f in os.listdir(checkpoint_dir):
        if re.match(r'model_\d+\.pth', f):
            epoch = extract_epoch_from_filename(f)
            if epoch is not None:
                checkpoint_files.append((epoch, f))
    
    if not checkpoint_files:
        print(f'No checkpoint files found in {checkpoint_dir}')
        return
    
    # Sort by epoch number
    checkpoint_files.sort(key=lambda x: x[0])
    
    print(f'Found {len(checkpoint_files)} checkpoints to process')
    print(f'Epochs: {[e for e, _ in checkpoint_files]}')
    print('=' * 60)
    
    # Initialize TensorBoard writer
    tensorboard_dir = os.path.join(checkpoint_dir, 'tensorboard')
    writer = SummaryWriter(log_dir=tensorboard_dir)
    print(f'TensorBoard logs will be saved to: {tensorboard_dir}')
    
    # Process each checkpoint
    results = []
    for epoch, filename in checkpoint_files:
        print(f'\n{"=" * 60}')
        print(f'Processing epoch {epoch}: {filename}')
        print('=' * 60)
        
        args.weight = os.path.join(checkpoint_dir, filename)
        segment_results = validation(args, writer=writer, epoch=epoch)
        results.append((epoch, segment_results))
        
        # Also log metrics to TensorBoard
        writer.add_scalar('Val/Accuracy', segment_results['accuracy'], epoch)
        writer.add_scalar('Val/IoU', segment_results['iou'], epoch)
        writer.add_scalar('Val/mIoU', segment_results['miou'], epoch)
        writer.add_scalar('Val/Precision', segment_results['precision'], epoch)
        writer.add_scalar('Val/Recall', segment_results['recall'], epoch)
        writer.add_scalar('Val/Dice', segment_results['dice'], epoch)
    
    writer.close()
    
    # Print summary
    print('\n' + '=' * 60)
    print('BATCH VALIDATION SUMMARY')
    print('=' * 60)
    print(f'{"Epoch":<8} {"Acc":<8} {"IoU":<8} {"mIoU":<8} {"Prec":<8} {"Recall":<8} {"Dice":<8}')
    print('-' * 56)
    for epoch, res in results:
        print(f'{epoch:<8} {res["accuracy"]:<8.4f} {res["iou"]:<8.4f} '
              f'{res["miou"]:<8.4f} {res["precision"]:<8.4f} '
              f'{res["recall"]:<8.4f} {res["dice"]:<8.4f}')
    print('=' * 60)
    print(f'TensorBoard logs saved to: {tensorboard_dir}')


if __name__ == '__main__':
    parser = ArgumentParser(description='Single-task model validation script')
    
    # Model and task configuration
    parser.add_argument(
        '--config', type=str, required=True,
        choices=['nano', 'small', 'medium', 'large'],
        help='Model configuration'
    )
    parser.add_argument(
        '--task', type=str, required=True,
        choices=['DA', 'LL'],
        help='Task type: DA (Drivable Area) or LL (Lane Line/Curb)'
    )
    
    # Single checkpoint mode
    parser.add_argument(
        '--weight', type=str, default='',
        help='Path to model weights (e.g., ./checkpoints/model_99.pth)'
    )
    parser.add_argument(
        '--tensorboard_dir', type=str, default='',
        help='TensorBoard log directory to append visualization results'
    )
    parser.add_argument(
        '--epoch', type=int, default=-1,
        help='Epoch number for TensorBoard logging (required with --tensorboard_dir)'
    )
    
    # Batch mode
    parser.add_argument(
        '--checkpoint_dir', type=str, default='',
        help='Directory containing checkpoint files for batch processing'
    )
    parser.add_argument(
        '--batch_all', action='store_true',
        help='Enable batch mode: process all model_*.pth files in checkpoint_dir'
    )
    
    # Visualization
    parser.add_argument(
        '--num_vis', type=int, default=4,
        help='Number of validation images to visualize (default: 4, 0 to disable)'
    )
    
    # Data loading
    parser.add_argument(
        '--num_workers', type=int, default=12,
        help='Number of parallel data loading workers (default: 12)'
    )
    parser.add_argument(
        '--batch_size', type=int, default=16,
        help='Batch size for validation (default: 16)'
    )
    parser.add_argument(
        '--hyp', type=str, default='./hyperparameters/twinlitev2_hyper.yaml',
        help='Path to hyperparameters YAML file'
    )
    
    # Inference options
    parser.add_argument(
        '--half', action='store_true',
        help='Use half precision (FP16) for inference'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Show progress bar during validation'
    )
    
    args = parser.parse_args()
    
    # Determine mode and validate arguments
    if args.batch_all:
        # Batch mode
        if not args.checkpoint_dir:
            parser.error('--checkpoint_dir is required when using --batch_all')
        batch_validation(args)
    else:
        # Single checkpoint mode
        if not args.weight:
            parser.error('--weight is required in single checkpoint mode')
        
        # Setup TensorBoard writer if requested
        writer = None
        epoch = args.epoch
        
        if args.tensorboard_dir:
            if args.epoch < 0:
                parser.error('--epoch is required when using --tensorboard_dir')
            writer = SummaryWriter(log_dir=args.tensorboard_dir)
            print(f'TensorBoard logs will be appended to: {args.tensorboard_dir}')
        
        validation(args, writer=writer, epoch=epoch)
        
        if writer is not None:
            writer.close()
            print('TensorBoard visualization saved.')
