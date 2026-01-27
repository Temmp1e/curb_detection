import torch
import torch.backends.cudnn as cudnn
import torch.optim.lr_scheduler
import yaml
from argparse import ArgumentParser
from pathlib import Path
import cv2

from model.model import SingleLiteNetPlus
from utils import val, netParams
from loss import SigleLoss
from demoDataset import LoadImages, LoadStreams
from tqdm import tqdm
import time
import numpy as np
import os
import shutil

"""
单任务推理脚本 - 用于 SingleLiteNetPlus 模型

使用示例：
# 测试车道线检测 (LL) - small 模型
python demo_singletask.py --task LL --config small --weight ./checkpoints/checkpoints_curb_small_v2/model_99.pth --source ../tmp/example.mp4 --save-dir inference/output_ll_small

# 测试可行驶区域 (DA) - small 模型
python demo_singletask.py --task DA --config small --weight ./checkpoints_da_small/model_99.pth --source ../tmp/example.mp4 --save-dir inference/output_da_small

# 测试 nano 模型
python demo_singletask.py --task LL --config nano --weight ../tmp/nano_ll.pth --source ../tmp/example.mp4 --save-dir inference/output_ll_nano

# v3测试
# large
python demo_singletask.py --task LL --config large --weight ./checkpoints/checkpoints_curb_large_v3/model_99.pth --source ../tmp/cycle.mp4 --save-dir inference/output_ll_large

# large constant lr
python demo_singletask.py --task LL --config large --weight ./checkpoints/checkpoints_curb_large_constant_lr_v3/model_99.pth --source ../tmp/cycle.mp4 --save-dir inference/output_ll_large

python demo_singletask.py --task LL --config large --weight ./checkpoints/checkpoints_curb_large_8bs/model_19.pth --source ../tmp/cycle.mp4 --save-dir inference/output_ll_large
python demo_singletask.py --task LL --config small --weight ./checkpoints/checkpoints_curb_small_8bs/model_19.pth --source ../tmp/cycle.mp4 --save-dir inference/output_ll_small

# optuna search large 30 epoch from scratch
python demo_singletask.py --task LL --config large --weight ./checkpoints/optuna_search_large_30_from_scratch/model_29.pth --source ../tmp/test_videos/ --save-dir inference/output_ll_large
# optuna search large 50 epoch from scratch
python demo_singletask.py --task LL --config large --weight ./checkpoints/optuna_search_large_50_from_scratch/model_49.pth --source ../tmp/test_videos/ --save-dir inference/output_ll_large
# optuna search large 100 epoch from scratch
python demo_singletask.py --task LL --config large --weight ./checkpoints/optuna_search_large_100_from_scratch/model_99.pth --source ../tmp/test_videos/ --save-dir inference/output_ll_large

# small
python demo_singletask.py --task LL --config small --weight ./checkpoints/checkpoints_curb_small_v3/model_99.pth --source ../tmp/cycle.mp4 --save-dir inference/output_ll_small
"""


def show_seg_result_single(img, seg_mask, task='LL'):
    """
    可视化单任务分割结果
    
    Args:
        img: 原始图像 (numpy array)
        seg_mask: 分割掩码 (numpy array)
        task: 任务类型，'LL' 为车道线检测，'DA' 为可行驶区域检测
    
    Returns:
        可视化结果图像
    """
    color_area = np.zeros((seg_mask.shape[0], seg_mask.shape[1], 3), dtype=np.uint8)
    
    if task == 'LL':
        # 车道线用红色显示
        color_area[seg_mask == 1] = [255, 0, 0]
    elif task == 'DA':
        # 可行驶区域用绿色显示
        color_area[seg_mask == 1] = [0, 255, 0]
    
    color_seg = color_area
    
    # Convert to BGR for OpenCV
    color_seg = color_seg[..., ::-1]
    
    # 创建遮罩
    color_mask = np.mean(color_seg, 2)
    
    # 叠加到原图
    img[color_mask != 0] = img[color_mask != 0] * 0.5 + color_seg[color_mask != 0] * 0.5
    img = img.astype(np.uint8)
    
    # 调整输出尺寸
    img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_LINEAR)
    
    return img


def detect(args):
    """
    执行单任务模型推理
    
    Args:
        args: 命令行参数
    """
    device = "cuda:0"
    half = True
    
    # 初始化单任务模型
    model = SingleLiteNetPlus(args)
    model = model.cuda()
    if half:
        model.half()  # 转换为 FP16 以加速推理
    
    # 设置数据加载器
    if args.source.isnumeric():
        cudnn.benchmark = True  # 对固定尺寸输入加速推理
        dataset = LoadStreams(args.source, img_size=args.img_size)
        bs = len(dataset)  # batch_size
    else:
        dataset = LoadImages(args.source, img_size=args.img_size)
        bs = 1  # batch_size
    
    # 创建输出目录
    if os.path.exists(args.save_dir):
        shutil.rmtree(args.save_dir)  # 删除旧目录
    os.makedirs(args.save_dir)  # 创建新目录
    
    # 初始化推理
    t0 = time.time()
    vid_path, vid_writer = None, None
    
    # 预热模型
    img = torch.zeros((1, 3, args.img_size, args.img_size), device=device)
    _ = model(img.half() if half else img) if device != 'cpu' else None
    
    # 加载训练好的权重
    print(f"加载权重: {args.weight}")
    model.load_state_dict(torch.load(args.weight, map_location=device))
    model.eval()
    
    print(f"开始推理 - 任务类型: {args.task}")
    
    # 推理循环
    for i, (path, img, img_det, vid_cap, shapes) in tqdm(enumerate(dataset), total=len(dataset)):
        if img.ndimension() == 3:
            img = img.unsqueeze(0)
        
        # 归一化并转换到GPU
        img = img.cuda().half() / 255.0 if half else img.cuda().float() / 255.0
        
        _, _, height, width = img.shape
        h, w, _ = img_det.shape
        pad_w, pad_h = shapes[1][1]
        pad_w = int(pad_w)
        pad_h = int(pad_h)
        
        # 执行推理
        seg_out = model(img)
        
        # 生成保存路径
        save_path = str(args.save_dir + '/' + Path(path).name) if dataset.mode != 'stream' else str(args.save_dir + '/' + "web.mp4")
        
        # 后处理：裁剪 padding 区域
        seg_predict = seg_out[:, :, pad_h:(height-pad_h), pad_w:(width-pad_w)]
        
        # 插值到原始图像尺寸
        seg_mask = torch.nn.functional.interpolate(seg_predict, size=(h, w), mode='bilinear')
        _, seg_mask = torch.max(seg_mask, 1)
        seg_mask = seg_mask.int().squeeze().cpu().numpy()
        
        # 可视化结果
        img_vis = show_seg_result_single(img_det, seg_mask, task=args.task)
        
        # 保存结果
        if dataset.mode == 'images':
            cv2.imwrite(save_path, img_vis)
        
        elif dataset.mode == 'video':
            if vid_path != save_path:  # 新视频
                vid_path = save_path
                if isinstance(vid_writer, cv2.VideoWriter):
                    vid_writer.release()  # 释放之前的 VideoWriter
                
                fourcc = 'mp4v'  # 输出视频编码格式
                fps = vid_cap.get(cv2.CAP_PROP_FPS)
                h, w, _ = img_det.shape
                vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*fourcc), fps, (1280, 720))
            vid_writer.write(img_vis)
        
        else:
            cv2.imshow('image', img_vis)
            cv2.waitKey(1)  # 1 millisecond
    
    # 释放资源
    if isinstance(vid_writer, cv2.VideoWriter):
        vid_writer.release()
    
    print(f"\n推理完成! 总耗时: {time.time() - t0:.2f}s")
    print(f"结果保存至: {args.save_dir}")


if __name__ == '__main__':
    parser = ArgumentParser(description='单任务模型推理脚本')
    parser.add_argument('--task', type=str, required=True, choices=["DA", "LL"], 
                        help='任务类型: DA=可行驶区域检测, LL=车道线检测')
    parser.add_argument('--weight', type=str, required=True, 
                        help='模型权重路径 (例如: ./checkpoints_curb_small/model_99.pth)')
    parser.add_argument('--source', type=str, default='inference/videos', 
                        help='输入源: 视频文件/图片文件夹/摄像头编号')
    parser.add_argument('--img-size', type=int, default=640, 
                        help='推理图像尺寸 (pixels)')
    parser.add_argument('--config', type=str, required=True, choices=["nano", "small", "medium", "large"], 
                        help='模型配置: nano/small/medium/large')
    parser.add_argument('--save-dir', type=str, default='inference/output_singletask', 
                        help='结果保存目录')
    
    opt = parser.parse_args()
    
    with torch.no_grad():
        detect(opt)

