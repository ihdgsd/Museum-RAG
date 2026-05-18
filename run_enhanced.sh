#!/bin/bash

# 文物AI智能问答系统 - 增强版启动脚本

echo "=========================================="
echo "🏺 文物AI智能问答系统 - 增强版"
echo "=========================================="

# 激活conda环境
source activate museum

# 设置环境变量
export CUDA_VISIBLE_DEVICES=4  # 使用GPU 4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GRADIO_TEMP_DIR=/data1/nxr/my_gradio_temp
mkdir -p $GRADIO_TEMP_DIR

echo ""
echo "📱 使用设备: CUDA (GPU 4)"
echo "🤖 模型路径: /data1/nxr/Qwen2.5-VL-7B-Instruct"
echo ""

# 启动应用
cd /data1/nxr/museum_vqa_demo-main
python app/gradio_enhanced_v2.py