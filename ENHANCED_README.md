# 🏺 文物AI智能问答系统 - 增强版

## ✨ 新增功能

### 1. 💬 多轮对话记忆
- **功能描述**：系统会记住之前的对话内容，支持上下文连贯的多轮问答
- **使用方式**：在"高级设置"中勾选"使用对话历史"
- **示例**：
  - 用户：这件文物是什么朝代的？
  - AI：这是唐代的文物...
  - 用户：它是什么材质的？（AI会自动关联到"它"指代这件文物）

### 2. ⚡ 流式输出
- **功能描述**：AI生成回答时实时显示，无需等待完整生成
- **用户体验**：可以看到AI"思考"的过程，响应更快
- **技术实现**：使用TextIteratorStreamer实现真正的流式生成

### 3. 🎯 Reranker重排
- **功能描述**：使用BGE-Reranker对检索结果进行二次排序，提高准确性
- **工作原理**：
  1. 先用BGE嵌入模型检索top-10相关文档
  2. 再用Reranker计算查询与文档的相关性分数
  3. 重排后选择top-5最相关的结果
- **优势**：比单纯的向量相似度更准确

### 4. 🔍 图片搜索（可选）
- **功能描述**：支持以图搜图、以文搜图、图文混合搜索
- **使用条件**：需要下载CLIP模型（openai/clip-vit-base-patch32）
- **搜索类型**：
  - 文本搜索：输入描述性文字搜索相似文物
  - 以图搜图：上传图片找相似的文物
  - 混合搜索：结合文本和图像特征

## 📁 文件结构

```
museum_vqa_demo-main/
├── core/                          # 核心模块
│   ├── __init__.py
│   ├── conversation_manager.py    # 多轮对话管理
│   ├── image_search.py            # 图片搜索
│   └── rag_engine.py              # RAG引擎（完整版）
├── app/
│   ├── gradio_enhanced_v2.py      # 增强版界面（推荐）
│   ├── gradio_enhanced.py         # 完整版界面
│   └── gradio_ui5.py              # 原版RAG界面
├── scripts/
│   └── build_image_index.py       # 构建图像索引
├── run_enhanced.sh                # 启动脚本
└── ENHANCED_README.md             # 本文档
```

## 🚀 快速开始

### 方式1：使用启动脚本（推荐）
```bash
./run_enhanced.sh
```

### 方式2：手动启动
```bash
# 激活环境
source /home/nxr/.conda/envs/museum/bin/activate museum

# 启动应用
python app/gradio_enhanced_v2.py
```

### 方式3：使用完整功能（需要CLIP模型）
```bash
# 先下载CLIP模型到本地
# 然后启动完整版
python app/gradio_enhanced.py
```

## 📊 功能对比

| 功能 | 原版 (gradio_ui5) | 增强版V2 | 完整版 |
|------|------------------|----------|--------|
| RAG知识库 | ✅ | ✅ | ✅ |
| 多轮对话 | ❌ | ✅ | ✅ |
| 流式输出 | ❌ | ✅ | ✅ |
| Reranker | ❌ | ✅ | ✅ |
| 图片搜索 | ❌ | ❌ | ✅ |
| 语音播报 | ✅ | ✅ | ✅ |

## 🔧 高级配置

### 修改对话历史长度
编辑 `app/gradio_enhanced_v2.py`：
```python
conv_manager = SimpleConversationManager(max_history=10)  # 修改为需要的轮数
```

### 调整检索参数
编辑 `app/gradio_enhanced_v2.py`：
```python
def retrieve_knowledge(query: str, top_k: int = 10)  # 修改top_k
def rerank_results(query: str, results: List[dict], top_k: int = 5)  # 修改重排数量
```

### 启用图片搜索
1. 下载CLIP模型
2. 构建图像索引：
```bash
python scripts/build_image_index.py
```
3. 使用完整版界面：
```bash
python app/gradio_enhanced.py
```

## 💡 使用技巧

### 多轮对话最佳实践
1. **开启对话历史**：在高级设置中勾选"使用对话历史"
2. **同一文物连续提问**：先问"这是什么朝代"，再问"它是什么材质"，AI会理解"它"指代
3. **适时清空对话**：讨论新文物时点击"清空对话"或"新会话"

### 获得更好回答的技巧
1. **开启RAG**：确保"使用RAG知识库"已勾选
2. **具体问题**：问"这件青铜器的铸造工艺是什么"比"这是什么"得到更详细的回答
3. **结合图片**：上传清晰的文物图片，AI能更好地理解

## 🐛 故障排除

### 显存不足
如果出现OOM错误，尝试：
```bash
# 只使用一块GPU
export CUDA_VISIBLE_DEVICES=0
```

### 模型加载失败
检查模型路径是否正确：
```bash
ls /data1/nxr/Qwen2.5-VL-7B-Instruct
```

### 知识库加载失败
检查文件是否存在：
```bash
ls /data1/nxr/museum_vqa_demo-main/artifact_index.faiss
ls /data1/nxr/museum_vqa_demo-main/artifact_chunks.pkl
```

## 📈 性能优化

### 加速首次响应
- 模型已预加载到内存，首次提问无需等待加载
- 流式输出让用户更快看到内容

### 减少显存占用
- 使用float16精度（已默认启用）
- 及时清理GPU缓存

## 📝 更新日志

### v2.0 (2024-04-27)
- ✅ 新增多轮对话记忆功能
- ✅ 新增流式输出功能
- ✅ 集成Reranker重排
- ✅ 优化界面交互
- ✅ 添加会话管理

### v1.0 (原版)
- ✅ RAG知识库问答
- ✅ 语音播报
- ✅ 基础图片展示

## 🤝 贡献

欢迎提交Issue和PR！

## 📄 许可证

MIT License
