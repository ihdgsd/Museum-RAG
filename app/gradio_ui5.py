#rag
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1" 
os.environ["GRADIO_TEMP_DIR"] = "/data1/nxr/my_gradio_temp"
os.makedirs("/data1/nxr/my_gradio_temp", exist_ok=True)

import torch
import pickle
import faiss
import numpy as np
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from sentence_transformers import SentenceTransformer
import gradio as gr
import edge_tts
import asyncio

# ==================== 1. 加载 Faiss 知识库 ====================
print("📚 正在加载文物知识库...")
FAISS_INDEX_PATH = "/data1/nxr/museum_vqa_demo-main/artifact_index.faiss"
CHUNKS_PATH = "/data1/nxr/museum_vqa_demo-main/artifact_chunks.pkl"
EMBEDDING_MODEL = "/data1/nxr/museum_vqa_demo-main/models/bge-small-zh-v1.5"

# 加载 Faiss 索引
knowledge_index = faiss.read_index(FAISS_INDEX_PATH)
with open(CHUNKS_PATH, 'rb') as f:
    kb_data = pickle.load(f)
knowledge_chunks = kb_data['chunks']
knowledge_metadata = kb_data['metadata']

# 加载嵌入模型
embedder = SentenceTransformer(EMBEDDING_MODEL)
print(f"✅ 知识库加载完成，共 {knowledge_index.ntotal} 条知识")

# ==================== 2. 检索函数 ====================
def retrieve_knowledge(query, top_k=3, threshold=0.5):
    """
    根据用户问题检索最相关的知识片段
    - top_k: 返回多少个最相关的片段（推荐 3-5 个）
    - threshold: 相似度阈值，低于此值的结果会被过滤
    """
    query_vec = embedder.encode([query], normalize_embeddings=True)
    scores, indices = knowledge_index.search(query_vec.astype('float32'), top_k)
    
    retrieved = []
    for i, idx in enumerate(indices[0]):
        if idx != -1 and scores[0][i] > threshold:
            retrieved.append({
                "text": knowledge_chunks[idx],
                "score": float(scores[0][i]),
                "metadata": knowledge_metadata[idx]
            })
    
    # 打印检索结果（调试用）
    print(f"\n🔍 检索: '{query}'")
    print(f"   找到 {len(retrieved)} 条相关知识")
    for r in retrieved:
        print(f"   - 相似度: {r['score']:.3f} | 类型: {r['metadata'].get('type', 'unknown')}")
    
    return retrieved

def format_retrieved_knowledge(retrieved):
    """格式化检索结果，用于增强 Prompt"""
    if not retrieved:
        return "（未找到直接相关的文物知识，请根据图片内容和你的常识回答）"
    
    formatted = []
    for i, item in enumerate(retrieved):
        formatted.append(f"[参考资料 {i+1}] (相关度: {item['score']:.2f})\n{item['text']}")
    
    return "\n\n".join(formatted)

# ==================== 3. 加载 Qwen 模型 ====================
MODEL_PATH = "/data1/nxr/Qwen2.5-VL-7B-Instruct"
print("🚀 正在加载 Qwen 模型...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    low_cpu_mem_usage=True
).eval()

processor = AutoProcessor.from_pretrained(MODEL_PATH)
print("✅ Qwen 模型加载完成")

# ==================== 4. RAG 问答函数 ====================
def qwen_answer_with_rag(image: Image.Image, user_question: str, top_k=3, threshold=0.5):
    """
    RAG 增强问答
    - 先检索知识库
    - 检索到的知识 + 图片 + 问题一起发给 Qwen
    """
    if not user_question or not user_question.strip():
        return "❓ 请输入你的问题"
    if image is None:
        return "🖼️ 请先选择或上传一张文物图片"
    
    print(f"\n{'='*50}")
    print(f"📝 用户问题: {user_question}")
    
    # Step 1: 检索相关知识
    retrieved = retrieve_knowledge(user_question, top_k=top_k, threshold=threshold)
    knowledge_context = format_retrieved_knowledge(retrieved)
    
    # Step 2: 构建增强 Prompt
    enhanced_prompt = f"""你是一位专业的文物专家。请根据以下【参考知识】和【用户问题】，结合图片内容给出准确、详细的回答。

【参考知识】（优先采用这些信息）
{knowledge_context}

【用户问题】
{user_question}

【回答要求】
1. 优先使用参考知识中的信息回答
2. 如果参考知识不足以回答，再结合图片内容和你的一般知识
3. 回答要具体、准确，不要说"我不知道"
4. 如果提到了具体文物，尽量给出年代、材质、产地等信息

请回答："""
    
    # Step 3: 调用 Qwen 模型
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": enhanced_prompt}
            ]
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    img_inputs, vid_inputs = process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=img_inputs,
        videos=vid_inputs,
        padding=True,
        return_tensors="pt"
    ).to("cuda")
    
    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
    
    gen_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
    res = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
    
    # 清理 GPU 缓存
    torch.cuda.empty_cache()
    
    print(f"✅ 回答生成完成")
    print(f"{'='*50}\n")
    
    return res

# ==================== 5. TTS 语音函数 ====================
async def text_to_speech_async(text):
    if not text or text.startswith("❓") or text.startswith("🖼️"):
        return None
    tts = edge_tts.Communicate(text, voice="zh-CN-XiaoyiNeural")
    save_path = "/data1/nxr/museum_vqa_demo-main/temp_answer.mp3"
    await tts.save(save_path)
    return save_path

def text_to_speech(text):
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(text_to_speech_async(text))
        loop.close()
        return result
    except Exception as e:
        print(f"TTS 错误: {e}")
        return None

# ==================== 6. Gradio 界面 ====================
# 获取图片列表
IMG_DIR = "/data1/nxr/museum_vqa_demo-main/data/images"
if os.path.exists(IMG_DIR):
    img_list = [f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
else:
    img_list = []

def select_img(img_name):
    if not img_name:
        return None
    img_path = os.path.join(IMG_DIR, img_name)
    return Image.open(img_path).convert("RGB")

def get_answer(drop_pil, upload_pil, q, top_k, threshold):
    """Gradio 接口函数"""
    use_img = upload_pil if upload_pil is not None else drop_pil
    return qwen_answer_with_rag(use_img, q, top_k=top_k, threshold=threshold)

# 构建界面
with gr.Blocks(title="文物AI智能问答｜RAG知识库增强", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🏺 文物多模态智能问答系统
    ### 基于 RAG（检索增强生成）技术
    - 下拉选择文物或上传图片
    - 系统会先从知识库检索相关知识
    - Qwen 结合图片 + 知识库给出准确回答
    """)
    
    with gr.Row():
        # 左侧：图片区域
        with gr.Column(scale=1):
            if img_list:
                drop_img = gr.Dropdown(label="📁 选择馆藏文物", choices=img_list)
            else:
                drop_img = gr.Dropdown(label="📁 选择馆藏文物", choices=["无可用图片"])
            img_show = gr.Image(label="🖼️ 文物图像", type="pil", height=400)
            upload_img = gr.Image(label="📤 或自行上传文物照片", type="pil", height=400)
        
        # 右侧：问答区域
        with gr.Column(scale=2):
            user_q = gr.Textbox(
                label="💬 你的问题",
                placeholder="例：这件文物是什么材质的？属于哪个时期？有什么历史背景？",
                lines=3
            )
            
            # 检索参数设置（高级选项）
            with gr.Accordion("⚙️ 高级设置（检索参数）", open=False):
                top_k_slider = gr.Slider(
                    minimum=1, maximum=10, value=3, step=1,
                    label="📊 检索知识数量 (top_k)",
                    info="返回多少个最相关的知识片段，推荐 3-5 个"
                )
                threshold_slider = gr.Slider(
                    minimum=0.3, maximum=0.9, value=0.5, step=0.05,
                    label="🎯 相似度阈值",
                    info="低于此值的知识会被过滤，值越高越精确"
                )
            
            ai_ans = gr.Textbox(label="🤖 Qwen 回答（基于知识库）", lines=12)
            
            with gr.Row():
                btn_ask = gr.Button("🔍 发送提问", variant="primary", size="lg")
                btn_read = gr.Button("🔊 朗读回答", size="lg")
            audio_out = gr.Audio(label="🎵 语音播报", type="filepath")
    
    # 绑定事件
    if img_list:
        drop_img.change(fn=select_img, inputs=drop_img, outputs=img_show)
    
    btn_ask.click(
        fn=get_answer,
        inputs=[img_show, upload_img, user_q, top_k_slider, threshold_slider],
        outputs=ai_ans
    )
    btn_read.click(fn=text_to_speech, inputs=ai_ans, outputs=audio_out)
    
    # 添加示例问题
    gr.Markdown("""
    ---
    ### 📋 示例问题
    - 这件文物是什么材质的？
    - 它可能来自哪个地区？
    - 它属于哪个历史时期？
    - 有什么历史背景或文化意义？
    """)

if __name__ == "__main__":
    # 自动找空闲端口
    ports = [7862, 7865, 8888, 3000, 5000]
    for port in ports:
        try:
            demo.queue().launch(server_name="0.0.0.0", server_port=port)
            print(f"\n✅ 服务启动成功！")
            print(f"🌐 访问地址: http://localhost:{port}")
            print(f"🌐 外部访问: http://你的服务器IP:{port}")
            break
        except OSError:
            print(f"⚠️  端口 {port} 被占用，尝试下一个...")
            continue