#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PyTorch 模型转换为 ONNX 格式工具

此脚本用于将 TwinLiteNetPlus 项目中的 SingleLiteNetPlus 模型的
PyTorch 权重文件（.pth）转换为 ONNX 格式，以便在 ONNX Runtime 等
推理引擎中使用。

典型用法示例:
  python convert_to_onnx.py --weight checkpoints_curb_small/model_99.pth \
                             --config small \
                             --output model_99.onnx

nano 模型:
  python convert_to_onnx.py --weight checkpoints_curb_nano/model_99.pth \
                             --config nano \
                             --output model_99.onnx

medium 模型:
  python convert_to_onnx.py --weight checkpoints_curb_medium/model_99.pth \
                             --config medium \
                             --output model_99.onnx

large 模型:
  python convert_to_onnx.py --weight checkpoints_curb_large/model_99.pth \
                             --config large \
                             --output model_99.onnx

作者: TwinLiteNetPlus
遵循: Google Python Style Guide
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# 添加 model 目录到 Python 路径
sys.path.append(str(Path(__file__).parent))

from model.model import SingleLiteNetPlus


def parse_arguments():
  """解析命令行参数。

  Returns:
    argparse.Namespace: 解析后的命令行参数对象。
  """
  parser = argparse.ArgumentParser(
      description='将 PyTorch 模型转换为 ONNX 格式',
      formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  
  parser.add_argument(
      '--weight',
      type=str,
      required=True,
      help='输入的 PyTorch 权重文件路径 (.pth)')
  
  parser.add_argument(
      '--config',
      type=str,
      required=True,
      choices=['nano', 'small', 'medium', 'large'],
      help='模型配置规模')
  
  parser.add_argument(
      '--output',
      type=str,
      default=None,
      help='输出的 ONNX 文件路径（默认与输入同名，后缀改为 .onnx）')
  
  parser.add_argument(
      '--img-size',
      type=int,
      default=640,
      help='输入图像尺寸（宽=高）')
  
  parser.add_argument(
      '--opset',
      type=int,
      default=11,
      help='ONNX opset 版本（推荐 11 以上）')
  
  parser.add_argument(
      '--simplify',
      action='store_true',
      help='是否使用 onnx-simplifier 简化模型（需要安装 onnx-simplifier）')
  
  parser.add_argument(
      '--verify',
      action='store_true',
      default=True,
      help='是否验证转换后的 ONNX 模型')
  
  parser.add_argument(
      '--dynamic-batch',
      action='store_true',
      help='是否使用动态 batch size（默认使用固定 batch=1）')
  
  return parser.parse_args()


def count_parameters(model):
  """计算模型的参数量。

  Args:
    model (nn.Module): PyTorch 模型。

  Returns:
    int: 模型的总参数量。
  """
  return sum(p.numel() for p in model.parameters())


def create_model(config):
  """根据配置创建 SingleLiteNetPlus 模型实例。

  Args:
    config (str): 模型配置规模，可选 ['nano', 'small', 'medium', 'large']。

  Returns:
    nn.Module: 创建的模型实例。
  """
  # 创建一个简单的参数对象，模拟 argparse 返回的参数
  class ModelArgs:
    def __init__(self, config_name):
      self.config = config_name
  
  args = ModelArgs(config)
  model = SingleLiteNetPlus(args)
  return model


def load_weights(model, weight_path):
  """加载预训练权重到模型。

  Args:
    model (nn.Module): 待加载权重的模型。
    weight_path (str): 权重文件路径。

  Returns:
    nn.Module: 加载权重后的模型。

  Raises:
    FileNotFoundError: 如果权重文件不存在。
    RuntimeError: 如果权重加载失败（如架构不匹配）。
  """
  if not os.path.exists(weight_path):
    raise FileNotFoundError(f'权重文件不存在: {weight_path}')
  
  print(f'正在加载权重: {weight_path}')
  
  try:
    # 使用 map_location='cpu' 确保在没有 GPU 的环境也能运行
    state_dict = torch.load(weight_path, map_location='cpu')
    
    # 处理可能的 state_dict 封装情况
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
      state_dict = state_dict['state_dict']
    
    # 加载权重
    model.load_state_dict(state_dict, strict=True)
    print('✓ 权重加载成功')
    
  except Exception as e:
    raise RuntimeError(f'权重加载失败: {str(e)}')
  
  return model


def export_to_onnx(model, output_path, img_size, opset_version, dynamic_batch=False):
  """将 PyTorch 模型导出为 ONNX 格式。

  Args:
    model (nn.Module): 待导出的 PyTorch 模型。
    output_path (str): 输出 ONNX 文件的路径。
    img_size (int): 输入图像尺寸。
    opset_version (int): ONNX opset 版本。
    dynamic_batch (bool): 是否使用动态 batch size。

  Raises:
    RuntimeError: 如果导出过程失败。
  """
  print('\n开始导出 ONNX 模型...')
  
  # 创建 dummy input
  dummy_input = torch.randn(1, 3, img_size, img_size)
  
  # 输入输出名称
  input_names = ['input']
  output_names = ['output']
  
  # 动态轴配置
  if dynamic_batch:
    # batch 维度动态，H/W 固定
    dynamic_axes = {
        'input': {0: 'batch_size'},   # 第 0 维（batch）动态
        'output': {0: 'batch_size'}   # 第 0 维（batch）动态
    }
  else:
    # 完全固定（包括 batch=1）
    dynamic_axes = None
  
  try:
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,  # 优化：常量折叠
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        verbose=False
    )
    
    print(f'✓ ONNX 模型已导出至: {output_path}')
    print(f'  - 输入名称: {input_names[0]}')
    if dynamic_batch:
      print(f'  - 输入形状: [batch_size, 3, {img_size}, {img_size}] (动态 batch)')
    else:
      print(f'  - 输入形状: [1, 3, {img_size}, {img_size}] (固定 batch)')
    print(f'  - 输出名称: {output_names[0]}')
    if dynamic_batch:
      print(f'  - 输出形状: [batch_size, 2, {img_size}, {img_size}] (动态 batch)')
    else:
      print(f'  - 输出形状: [1, 2, {img_size}, {img_size}] (固定 batch)')
    print(f'  - Opset 版本: {opset_version}')
    
  except Exception as e:
    raise RuntimeError(f'ONNX 导出失败: {str(e)}')


def verify_onnx_model(onnx_path):
  """验证导出的 ONNX 模型的正确性。

  Args:
    onnx_path (str): ONNX 模型文件路径。

  Raises:
    ImportError: 如果 onnx 库未安装。
    RuntimeError: 如果验证失败。
  """
  try:
    import onnx
    from onnx import checker
  except ImportError:
    print('⚠ 警告: onnx 库未安装，跳过验证步骤')
    print('  安装命令: pip install onnx')
    return
  
  print('\n验证 ONNX 模型...')
  
  try:
    # 加载 ONNX 模型
    onnx_model = onnx.load(onnx_path)
    
    # 检查模型格式是否正确
    checker.check_model(onnx_model)
    
    # 打印模型信息
    print('✓ ONNX 模型验证通过')
    print(f'  - IR 版本: {onnx_model.ir_version}')
    print(f'  - Producer: {onnx_model.producer_name}')
    
    # 打印输入输出信息
    graph = onnx_model.graph
    print(f'  - 输入节点数: {len(graph.input)}')
    print(f'  - 输出节点数: {len(graph.output)}')
    print(f'  - 总节点数: {len(graph.node)}')
    
  except Exception as e:
    raise RuntimeError(f'ONNX 模型验证失败: {str(e)}')


def simplify_onnx_model(onnx_path):
  """使用 onnx-simplifier 简化 ONNX 模型。

  Args:
    onnx_path (str): ONNX 模型文件路径。

  Raises:
    ImportError: 如果 onnx-simplifier 库未安装。
  """
  try:
    import onnx
    from onnxsim import simplify
  except ImportError:
    print('⚠ 警告: onnxsim 库未安装，跳过简化步骤')
    print('  安装命令: pip install onnx-simplifier')
    return
  
  print('\n简化 ONNX 模型...')
  
  try:
    # 加载原始模型
    onnx_model = onnx.load(onnx_path)
    
    # 简化模型
    model_simplified, check = simplify(onnx_model)
    
    if check:
      # 保存简化后的模型
      onnx.save(model_simplified, onnx_path)
      print('✓ ONNX 模型简化成功')
    else:
      print('⚠ 警告: ONNX 模型简化验证失败，保持原模型')
      
  except Exception as e:
    print(f'⚠ 警告: ONNX 模型简化失败: {str(e)}')


def main():
  """主函数：执行完整的模型转换流程。"""
  # 解析命令行参数
  args = parse_arguments()
  
  # 确定输出路径
  if args.output is None:
    # 默认：与输入文件同目录，文件名相同但后缀改为 .onnx
    weight_path = Path(args.weight)
    args.output = str(weight_path.parent / (weight_path.stem + '.onnx'))
  
  # 打印配置信息
  print('=' * 60)
  print('PyTorch 模型转 ONNX 格式')
  print('=' * 60)
  print(f'模型配置: {args.config}')
  print(f'输入权重: {args.weight}')
  print(f'输出路径: {args.output}')
  print(f'输入尺寸: {args.img_size}x{args.img_size}')
  print(f'Batch 模式: {"动态 batch" if args.dynamic_batch else "固定 batch=1"}')
  print(f'Opset 版本: {args.opset}')
  print('=' * 60)
  
  # 1. 创建模型
  print('\n[1/5] 创建模型...')
  model = create_model(args.config)
  num_params = count_parameters(model)
  print(f'✓ 模型创建成功')
  print(f'  - 参数量: {num_params:,}')
  
  # 2. 加载权重
  print('\n[2/5] 加载权重...')
  model = load_weights(model, args.weight)
  
  # 3. 设置为评估模式
  print('\n[3/5] 设置模型为评估模式...')
  model.eval()
  print('✓ 模型已设置为评估模式')
  
  # 4. 导出为 ONNX
  print('\n[4/5] 导出 ONNX 模型...')
  with torch.no_grad():
    export_to_onnx(model, args.output, args.img_size, args.opset, args.dynamic_batch)
  
  # 5. 验证和简化（可选）
  print('\n[5/5] 后处理...')
  
  if args.verify:
    verify_onnx_model(args.output)
  
  if args.simplify:
    simplify_onnx_model(args.output)
  
  # 完成
  file_size = os.path.getsize(args.output) / (1024 * 1024)  # MB
  print('\n' + '=' * 60)
  print(f'✓ 转换完成！')
  print(f'  文件大小: {file_size:.2f} MB')
  print(f'  保存路径: {args.output}')
  print('=' * 60)
  
  # 使用提示
  print('\n使用示例（ONNX Runtime）:')
  print('```python')
  print('import onnxruntime as ort')
  print('import numpy as np')
  print('')
  print(f'# 加载模型')
  print(f'session = ort.InferenceSession("{args.output}")')
  print('')
  if args.dynamic_batch:
    print(f'# 准备输入（支持动态 batch）')
    print(f'input_data = np.random.randn(1, 3, {args.img_size}, {args.img_size}).astype(np.float32)  # batch=1')
    print(f'# 或者 batch=4:')
    print(f'# input_data = np.random.randn(4, 3, {args.img_size}, {args.img_size}).astype(np.float32)')
  else:
    print(f'# 准备输入（固定 batch=1）')
    print(f'input_data = np.random.randn(1, 3, {args.img_size}, {args.img_size}).astype(np.float32)')
  print('')
  print(f'# 推理')
  print(f'outputs = session.run(None, {{"input": input_data}})')
  print(f'print("输出形状:", outputs[0].shape)  # (1, 2, {args.img_size}, {args.img_size})')
  print('```')


if __name__ == '__main__':
  main()

