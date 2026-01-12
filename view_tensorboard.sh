#!/bin/bash
# TensorBoard 查看脚本

# 设置颜色
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  TensorBoard 可视化启动脚本${NC}"
echo -e "${GREEN}========================================${NC}"

# 检查训练日志目录是否存在
LOG_DIR="./checkpoints_curb_nano/tensorboard"
# LOG_DIR="./checkpoints_curb_small/tensorboard"
if [ ! -d "$LOG_DIR" ]; then
    echo -e "${YELLOW}警告: 日志目录不存在: $LOG_DIR${NC}"
    echo "请先运行训练脚本生成日志"
    exit 1
fi

# 设置端口（可修改）
PORT=6006

# 检查端口是否被占用
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1 ; then
    echo -e "${YELLOW}端口 $PORT 已被占用，尝试使用 6007...${NC}"
    PORT=6007
fi

echo ""
echo -e "${GREEN}启动 TensorBoard...${NC}"
echo "日志目录: $LOG_DIR"
echo "访问地址: http://localhost:$PORT"
echo ""
echo "按 Ctrl+C 停止 TensorBoard"
echo ""

# 启动 TensorBoard
tensorboard --logdir=$LOG_DIR --port=$PORT --bind_all

