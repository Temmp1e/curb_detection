#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 TwinLiteNetPlus 双头模型中提取 LL 头并转换为 ONNX

此脚本用于：
1. 加载 TwinLiteNetPlus（双头）模型的权重
2. 提取 LL（车道线检测）头的权重
3. 创建 SingleLiteNetPlus 模型并加载提取的权重
4. 转换为 ONNX 格式（固定 batch=1）

典型用法示例:
  python extract_ll_to_onnx.py --weight ../tmp/medium.pth \
                                --config medium \
                                --output medium_ll_only.onnx

作者: TwinLiteNetPlus
遵循: Google Python Style Guide
"""

import argparse
import os
import sys
from pathlib import Path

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
      description='从双头模型提取 LL 头并转换为 ONNX',
      formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  
  parser.add_argument(
      '--weight',
      type=str,
      required=True,
      help='输入的双头模型权重文件路径 (.pth)')
  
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
      help='输出的 ONNX 文件路径（默认为 <config>_ll_only.onnx）')
  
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
      '--verify',
      action='store_true',
      default=True,
      help='是否验证转换后的 ONNX 模型')
  
  return parser.parse_args()


def extract_ll_weights(twin_state_dict):
  """从双头模型的 state_dict 中提取 LL 头权重。

  Args:
    twin_state_dict (dict): 双头模型的 state_dict。

  Returns:
    dict: 单头模型格式的 state_dict（只包含 LL 头）。
  """
  single_state_dict = {}
  
  # 1. 复制共享的编码器权重（不包含 _da 或 _ll 后缀的）
  for key, value in twin_state_dict.items():
    # 编码器和 CAAM 模块的权重
    if not any(x in key for x in ['_da', '_ll']):
      single_state_dict[key] = value
  
  # 2. 提取 LL 头的权重并重命名（去掉 _ll 后缀）
  for key, value in twin_state_dict.items():
    if '_ll' in key:
      # up_1_ll -> up_1, up_2_ll -> up_2, out_ll -> out
      new_key = key.replace('_ll', '')
      single_state_dict[new_key] = value
  
  return single_state_dict


def count_parameters(model):
  """计算模型的参数量。

  Args:
    model (nn.Module): PyTorch 模型。

  Returns:
    int: 模型的总参数量。
  """
  return sum(p.numel() for p in model.parameters())


def create_single_model(config):
  """根据配置创建 SingleLiteNetPlus 模型实例。

  Args:
    config (str): 模型配置规模，可选 ['nano', 'small', 'medium', 'large']。

  Returns:
    nn.Module: 创建的单头模型实例。
  """
  class ModelArgs:
    def __init__(self, config_name):
      self.config = config_name
  
  args = ModelArgs(config)
  model = SingleLiteNetPlus(args)
  return model


def load_and_extract_weights(model, twin_weight_path):
  """加载双头模型权重并提取 LL 头权重到单头模型。

  Args:
    model (nn.Module): 单头模型实例。
    twin_weight_path (str): 双头模型权重文件路径。

  Returns:
    nn.Module: 加载权重后的单头模型。

  Raises:
    FileNotFoundError: 如果权重文件不存在。
    RuntimeError: 如果权重提取或加载失败。
  """
  if not os.path.exists(twin_weight_path):
    raise FileNotFoundError(f'权重文件不存在: {twin_weight_path}')
  
  print(f'正在加载双头模型权重: {twin_weight_path}')
  
  try:
    # 加载双头模型权重
    twin_state_dict = torch.load(twin_weight_path, map_location='cpu')
    
    # 处理可能的封装
    if isinstance(twin_state_dict, dict) and 'state_dict' in twin_state_dict:
      twin_state_dict = twin_state_dict['state_dict']
    
    print('✓ 双头模型权重加载成功')
    print(f'  - 双头模型键数: {len(twin_state_dict)}')
    
    # 提取 LL 头权重
    print('\n正在提取 LL 头权重...')
    single_state_dict = extract_ll_weights(twin_state_dict)
    print(f'✓ LL 头权重提取成功')
    print(f'  - 单头模型键数: {len(single_state_dict)}')
    
    # 加载到单头模型
    print('\n正在加载权重到单头模型...')
    model.load_state_dict(single_state_dict, strict=True)
    print('✓ 权重加载成功')
    
  except Exception as e:
    raise RuntimeError(f'权重提取/加载失败: {str(e)}')
  
  return model


def export_to_onnx(model, output_path, img_size, opset_version):
  """将 PyTorch 模型导出为 ONNX 格式（固定 batch=1）。

  Args:
    model (nn.Module): 待导出的 PyTorch 模型。
    output_path (str): 输出 ONNX 文件的路径。
    img_size (int): 输入图像尺寸。
    opset_version (int): ONNX opset 版本。

  Raises:
    RuntimeError: 如果导出过程失败。
  """
  print('\n开始导出 ONNX 模型（固定 batch=1）...')
  
  # 创建 dummy input (batch=1)
  dummy_input = torch.randn(1, 3, img_size, img_size)
  
  # 输入输出名称
  input_names = ['input']
  output_names = ['ll_output']  # 车道线输出
  
  # 固定所有维度（包括 batch=1）
  dynamic_axes = None
  
  try:
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        verbose=False
    )
    
    print(f'✓ ONNX 模型已导出至: {output_path}')
    print(f'  - 输入名称: {input_names[0]}')
    print(f'  - 输入形状: [1, 3, {img_size}, {img_size}] (固定 batch=1)')
    print(f'  - 输出名称: {output_names[0]}')
    print(f'  - 输出形状: [1, 2, {img_size}, {img_size}] (LL 车道线)')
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


def main():
  """主函数：执行完整的提取和转换流程。"""
  # 解析命令行参数
  args = parse_arguments()
  
  # 确定输出路径
  if args.output is None:
    args.output = f'{args.config}_ll_only.onnx'
  
  # 打印配置信息
  print('=' * 60)
  print('从双头模型提取 LL 头并转换为 ONNX')
  print('=' * 60)
  print(f'模型配置: {args.config}')
  print(f'输入权重: {args.weight}')
  print(f'输出路径: {args.output}')
  print(f'输入尺寸: {args.img_size}x{args.img_size}')
  print(f'Batch 模式: 固定 batch=1')
  print(f'提取头类型: LL（车道线检测）')
  print(f'Opset 版本: {args.opset}')
  print('=' * 60)
  
  # 1. 创建单头模型
  print('\n[1/4] 创建单头模型...')
  model = create_single_model(args.config)
  num_params = count_parameters(model)
  print(f'✓ 单头模型创建成功')
  print(f'  - 参数量: {num_params:,}')
  
  # 2. 加载双头权重并提取 LL 头
  print('\n[2/4] 加载并提取权重...')
  model = load_and_extract_weights(model, args.weight)
  
  # 3. 设置为评估模式
  print('\n[3/4] 设置模型为评估模式...')
  model.eval()
  print('✓ 模型已设置为评估模式')
  
  # 4. 导出为 ONNX
  print('\n[4/4] 导出 ONNX 模型...')
  with torch.no_grad():
    export_to_onnx(model, args.output, args.img_size, args.opset)
  
  # 验证（可选）
  if args.verify:
    verify_onnx_model(args.output)
  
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
  print(f'# 准备输入（固定 batch=1）')
  print(f'input_data = np.random.randn(1, 3, {args.img_size}, {args.img_size}).astype(np.float32)')
  print('')
  print(f'# 推理（只输出车道线检测结果）')
  print(f'outputs = session.run(None, {{"input": input_data}})')
  print(f'll_output = outputs[0]  # 车道线分割结果')
  print(f'print("LL 输出形状:", ll_output.shape)  # (1, 2, {args.img_size}, {args.img_size})')
  print('```')


if __name__ == '__main__':
  main()
