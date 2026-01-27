#!/bin/bash
# TensorBoard 查看脚本 - 支持多实验对比

# 设置颜色
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  TensorBoard 可视化启动脚本${NC}"
echo -e "${GREEN}========================================${NC}"

# ============================================
# 配置区域 - 根据需要修改
# ============================================

# 方式1: 指定父目录（自动发现所有子目录）
LOG_DIR="./checkpoints_curb_small/tensorboard"

# 方式2: 比较多个实验（取消注释下面的行）
# LOG_DIR="./checkpoints"  # 包含多个实验的父目录

# 方式3: 使用 logdir_spec 精确指定（取消注释并修改）
# USE_LOGDIR_SPEC=true
# LOGDIR_SPEC="small:./checkpoints_curb_small/tensorboard,medium:./checkpoints_curb_medium/tensorboard"

# ============================================

# 设置端口
PORT=6006

# 检查端口是否被占用
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1 ; then
    echo -e "${YELLOW}端口 $PORT 已被占用，尝试使用 6007...${NC}"
    PORT=6007
fi

echo ""
echo -e "${CYAN}提示: 修改此脚本顶部的 LOG_DIR 变量来切换查看不同的实验${NC}"
echo ""

# 根据配置启动 TensorBoard
if [ "${USE_LOGDIR_SPEC:-false}" = true ]; then
    echo -e "${GREEN}启动 TensorBoard (使用 logdir_spec)...${NC}"
    echo "实验配置: $LOGDIR_SPEC"
    tensorboard --logdir_spec=$LOGDIR_SPEC --port=$PORT --bind_all
else
    if [ ! -d "$LOG_DIR" ]; then
        echo -e "${YELLOW}警告: 日志目录不存在: $LOG_DIR${NC}"
        echo "请先运行训练脚本生成日志，或修改脚本中的 LOG_DIR 变量"
        exit 1
    fi
    
    echo -e "${GREEN}启动 TensorBoard...${NC}"
    echo "日志目录: $LOG_DIR"
    echo "访问地址: http://localhost:$PORT"
    echo ""
    echo "按 Ctrl+C 停止 TensorBoard"
    echo ""
    
    tensorboard --logdir=$LOG_DIR --port=$PORT --bind_all
fi
