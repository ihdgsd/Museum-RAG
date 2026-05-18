# 🏺 MuseAI - 文物多模态智能问答系统

> **Museum AI Assistant** - 基于大语言模型的博物馆展品智能问答系统，实现图像理解、知识检索、多轮对话的全流程闭环

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-4.0+-orange.svg)](https://gradio.app/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-purple.svg)](https://www.langchain.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 项目概述

**MuseAI** 是一个面向博物馆场景的多模态智能问答系统，旨在解决以下核心问题：

| 问题 | 解决方案 |
|------|----------|
| 🖼️ **文物图像理解困难** | Qwen2.5-VL 多模态模型自动识别和描述 |
| 📚 **知识分散难以检索** | FAISS 向量检索 + RAG 增强回答 |
| 💬 **多轮对话上下文断裂** | 会话级记忆管理（短期+长期记忆） |
| 🔊 **缺乏语音交互** | Edge-TTS 中文语音合成 |
| �️ **图像搜索能力不足** | CLIP + FAISS 实现以图搜图 |

## ✨ 功能特性

- **🖼️ 多模态图像理解**: 基于 Qwen2.5-VL 模型，自动生成文物图像描述
- **📚 RAG 知识增强**: 本地知识库检索，回答更准确、更具专业性
- **💬 多轮对话记忆**: 支持上下文连贯的多轮问答，理解指代和话题切换
- **🔍 图像语义搜索**: 支持以图搜图、以文搜图，快速找到相似展品
- **⚡ 流式输出**: 实时打字效果，提升用户体验
- **🎯 LangChain Agent**: 智能判断是否需要调用工具检索知识库
- **🔊 语音播报**: 基于 Edge-TTS 的自然中文语音合成

## 🛠️ 技术栈

| 分类 | 技术 | 版本 | 作用 |
|------|------|------|------|
| **多模态模型** | Qwen2.5-VL-7B-Instruct | - | 图像理解与问答生成 |
| **嵌入模型** | BGE-Small-ZH-V1.5 | - | 文本向量化 |
| **向量检索** | FAISS | 1.7.x | 高效相似性搜索 |
| **图像特征** | CLIP | OpenAI | 图像语义提取 |
| **LLM 框架** | LangChain / LangGraph | 0.2+ | Agent 构建与工具调用 |
| **Web 界面** | Gradio | 4.0+ | 快速构建交互式界面 |
| **语音合成** | Edge-TTS | - | 中文语音生成 |
| **深度学习** | PyTorch | 2.0+ | 模型推理 |
| **语言** | Python | 3.10+ | 开发语言 |

## 📁 项目结构

```
MuseAI/
├── app/                    # 应用入口
│   ├── gradio_enhanced_v2.py    # 主界面（LangChain Agent版）⭐
│   ├── gradio_enhanced.py       # 增强版界面
│   └── gradio_ui*.py            # 历史版本（保留参考）
├── core/                   # 核心模块
│   ├── conversation_manager.py  # 多轮对话记忆管理
│   ├── rag_engine.py            # RAG检索引擎
│   ├── image_search.py          # 图像搜索模块
│   └── __init__.py
├── data/                   # 数据目录
│   ├── images/              # 文物图像库（示例数据）
│   ├── knowledge.txt        # 知识库文本
│   └── qa_results.json      # QA结果记录
├── models/                 # 模型目录
│   └── bge-small-zh-v1.5/  # BGE嵌入模型（已包含）
├── scripts/                # 工具脚本
│   └── build_image_index.py # 构建图像FAISS索引
├── utils/                  # 工具函数
│   └── download_met_images.py # 大都会博物馆数据集下载
├── requirements.txt        # Python依赖列表
├── run_enhanced.sh         # 一键启动脚本
└── README.md               # 项目说明文档
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 创建并激活虚拟环境
conda create -n museai python=3.10
conda activate museai

# 安装依赖
pip install -r requirements.txt
```

### 2. 模型下载

**Qwen2.5-VL-7B-Instruct**（放置于 `/data1/nxr/Qwen2.5-VL-7B-Instruct`）

```bash
# 从 HuggingFace 下载（需安装 git-lfs）
git lfs install
git clone https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct /data1/nxr/Qwen2.5-VL-7B-Instruct
```

### 3. 启动应用

```bash
# 方式1：使用启动脚本（推荐）
./run_enhanced.sh

# 方式2：直接运行
python app/gradio_enhanced_v2.py
```

### 4. 访问界面

打开浏览器访问 `http://localhost:7862`

## 📖 使用说明

### 基本操作流程

1. **上传图片**: 点击上传区域或从下拉菜单选择示例文物图片
2. **输入问题**: 在文本框中输入关于文物的问题（如"这件文物是什么？"）
3. **发送提问**: 点击发送按钮或按 Enter 键
4. **查看回答**: 系统会实时生成回答（流式输出）
5. **语音播报**: 点击朗读按钮听取语音回答

### 高级功能

| 功能 | 说明 |
|------|------|
| **RAG 模式** | 启用后从知识库检索相关信息，回答更准确 |
| **对话历史** | 自动保存上下文，支持多轮连贯问答 |
| **新会话** | 开始全新对话，清空当前上下文 |
| **图片选择** | 从示例图片库中快速选择文物图片 |

## 🧠 核心技术实现

### 1. 多轮对话记忆机制

```
┌─────────────────────────────────────────────────────────────┐
│                    ConversationManager                       │
├─────────────────────────────────────────────────────────────┤
│  短期记忆 (Short-term)                                      │
│  ├── history: List[ConversationTurn]                        │
│  └── 保留最近 10 轮对话，滑动窗口管理                         │
├─────────────────────────────────────────────────────────────┤
│  长期记忆 (Long-term)                                       │
│  ├── topic_stack: 话题堆栈，记录话题变化                      │
│  └── extracted_entities: 实体跟踪，记录讨论过的文物信息        │
├─────────────────────────────────────────────────────────────┤
│  Session 管理                                               │
│  ├── session_id: MD5(time + image_id) 唯一标识               │
│  └── session_timeout: 1小时自动清理过期会话                   │
└─────────────────────────────────────────────────────────────┘
```

### 2. RAG 检索流程

```
用户提问
    ↓
文本向量化 (BGE-Small-ZH)
    ↓
FAISS 向量检索
    ↓
知识库匹配（返回 Top-K 相关知识）
    ↓
Prompt 构建（历史 + 知识 + 问题）
    ↓
Qwen2.5-VL 生成回答
    ↓
流式输出给用户
```

### 3. LangChain Agent 决策流程

```
问题输入 → Agent 分析
              ↓
     是否需要检索知识库？
        ↓            ↓
       是            否
        ↓            ↓
  调用检索工具    直接回答
        ↓
   知识增强 Prompt
        ↓
    生成回答
```

## 🔧 配置说明

### 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `CUDA_VISIBLE_DEVICES` | 指定使用的 GPU 设备编号 | `0` |
| `MODEL_PATH` | Qwen2.5-VL 模型路径 | `/data1/nxr/Qwen2.5-VL-7B-Instruct` |

### 启动脚本配置

```bash
# run_enhanced.sh
export CUDA_VISIBLE_DEVICES=4  # 使用第5张GPU（根据实际情况修改）
python app/gradio_enhanced_v2.py
```

## 📊 性能优化

- **模型量化**: 支持 FP16/INT8 量化，减少显存占用
- **流式输出**: 降低用户等待感知时间
- **缓存机制**: 图像特征和检索结果缓存
- **优雅降级**: GPU 不可用时自动切换到 CPU

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

### 开发流程

1. Fork 本仓库
2. 创建特性分支 `git checkout -b feature/xxx`
3. 提交更改 `git commit -am 'feat: add xxx feature'`
4. 推送到分支 `git push origin feature/xxx`
5. 创建 Pull Request

### 代码规范

- 使用 `black` 进行代码格式化
- 使用 `flake8` 进行代码检查
- 保持代码注释清晰

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) - 阿里云多模态大语言模型
- [LangChain](https://www.langchain.com/) - LLM 应用开发框架
- [Gradio](https://gradio.app/) - 快速构建机器学习演示界面
- [FAISS](https://github.com/facebookresearch/faiss) - Facebook 向量检索库
- [CLIP](https://openai.com/research/clip) - OpenAI 图像-文本匹配模型

---

⭐ 如果这个项目对你有帮助，请给个 Star！