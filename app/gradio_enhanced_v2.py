"""
增强版Gradio界面 - LangChain Agent版
集成：多轮对话、流式输出、RAG检索、Agent工具调用
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
import sys
import asyncio
import gradio as gr
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pickle
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, TextIteratorStreamer
from qwen_vl_utils import process_vision_info
import edge_tts

# LangChain相关导入
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.tools import BaseTool
from langchain_classic.chains import RetrievalQA
from langgraph.prebuilt import create_react_agent

# 设置临时目录
os.environ["GRADIO_TEMP_DIR"] = os.path.join(os.path.dirname(__file__), "temp")
os.makedirs(os.environ["GRADIO_TEMP_DIR"], exist_ok=True)

# ==================== 全局模型加载 ====================
print("🚀 正在加载模型...")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"📱 使用设备: {DEVICE}")

# 加载Qwen模型
QWEN_PATH = "/data1/nxr/Qwen2.5-VL-7B-Instruct"
print(f"🤖 加载Qwen模型...")
qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    QWEN_PATH,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto" if DEVICE == "cuda" else "cpu",
    low_cpu_mem_usage=True
).eval()
qwen_processor = AutoProcessor.from_pretrained(QWEN_PATH)

# 加载嵌入模型
EMBED_PATH = "/data1/nxr/museum_vqa_demo-main/models/bge-small-zh-v1.5"
print(f"📊 加载嵌入模型...")
embeddings = HuggingFaceEmbeddings(model_name=EMBED_PATH)

# 加载知识库
CHUNKS_PATH = "/data1/nxr/museum_vqa_demo-main/artifact_chunks.pkl"
print(f"📚 加载知识库...")
with open(CHUNKS_PATH, 'rb') as f:
    kb_data = pickle.load(f)

# 创建FAISS向量库
vector_store = FAISS.from_texts(
    texts=kb_data['chunks'],
    embedding=embeddings,
    metadatas=kb_data['metadata']
)
retriever = vector_store.as_retriever(search_kwargs={"k": 10})
print(f"✅ 知识库加载完成，共 {len(kb_data['chunks'])} 条知识")
print("✅ 所有模型加载完成！")

# ==================== LangChain工具定义 ====================
class MuseumKnowledgeTool(BaseTool):
    name: str = "museum_knowledge_search"
    description: str = "用于检索文物相关知识，当用户询问文物的历史、年代、材质、文化背景等问题时使用"
    
    def _run(self, query: str):
        qa_chain = RetrievalQA.from_chain_type(
            llm=qwen_model,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
        result = qa_chain({"query": query})
        return result["result"]
    
    async def _arun(self, query: str):
        return self._run(query)

# 创建工具列表
tools = [MuseumKnowledgeTool()]

# 创建Agent（使用langgraph新版本API）
print("🎯 初始化LangChain Agent...")

# 使用langgraph的create_react_agent创建Agent
agent_executor = create_react_agent(
    model=qwen_model,
    tools=tools
)

# ==================== 对话管理 ====================
class ConversationManager:
    def __init__(self, max_history=10):
        self.sessions = {}
        self.max_history = max_history
    
    def create_session(self):
        import hashlib, time
        session_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:12]
        self.sessions[session_id] = []
        return session_id
    
    def add_turn(self, session_id, role, content):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"role": role, "content": content})
        if len(self.sessions[session_id]) > self.max_history * 2:
            self.sessions[session_id] = self.sessions[session_id][-self.max_history * 2:]
    
    def get_history(self, session_id):
        return self.sessions.get(session_id, [])
    
    def clear(self, session_id):
        if session_id in self.sessions:
            self.sessions[session_id] = []

conv_manager = ConversationManager()

# ==================== 语音合成 ====================
async def text_to_speech_async(text, voice="zh-CN-XiaoyiNeural"):
    if not text or text.startswith("❓") or text.startswith("🖼️"):
        return None
    save_path = "/data1/nxr/museum_vqa_demo-main/temp_answer.mp3"
    try:
        tts = edge_tts.Communicate(text, voice=voice)
        await tts.save(save_path)
        return save_path
    except Exception as e:
        print(f"TTS错误: {e}")
        return None

def text_to_speech(text):
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(text_to_speech_async(text))
        loop.close()
        return result
    except Exception as e:
        print(f"TTS错误: {e}")
        return None

# ==================== 直接生成回答 ====================
def direct_answer_stream(image, question, history=None):
    """流式生成回答 - 真正的实时输出"""
    # 构建对话历史
    history_items = []
    if history:
        for turn in history[-4:]:
            role = turn["role"]
            content = turn["content"]
            # 清理内容中的格式标签和重复文本
            if isinstance(content, str):
                content = content.replace("system\n", "").replace("user\n", "").replace("assistant\n", "")
                content = content.replace("You are a helpful assistant.", "").strip()
                # 清理JSON格式的内容
                if content.startswith("[") and content.endswith("]"):
                    try:
                        import json
                        content = json.loads(content)
                        if isinstance(content, list) and content:
                            content = content[0].get("text", str(content)) if isinstance(content[0], dict) else str(content)
                        else:
                            content = str(content)
                    except:
                        pass
            history_items.append({"role": role, "content": content})
    
    # 构建消息
    user_content = [{"type": "image", "image": image}] if image else []
    user_content.append({"type": "text", "text": question})
    
    messages = []
    
    # 添加历史记录（仅添加assistant和user角色）
    for item in history_items:
        if item["role"] in ["user", "assistant"] and item["content"]:
            if item["role"] == "assistant":
                messages.append({"role": "assistant", "content": [{"type": "text", "text": item["content"]}]})
            else:
                messages.append({"role": "user", "content": [{"type": "text", "text": item["content"]}]})
    
    # 添加当前用户消息
    messages.append({
        "role": "user",
        "content": user_content
    })
    
    text = qwen_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    img_inputs, vid_inputs = process_vision_info(messages)
    
    inputs = qwen_processor(
        text=[text],
        images=img_inputs,
        videos=vid_inputs,
        padding=True,
        return_tensors="pt"
    ).to(DEVICE)
    
    # 使用流式输出
    streamer = TextIteratorStreamer(qwen_processor, skip_prompt=True, skip_special_tokens=True)
    
    # 在后台生成
    import threading
    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=300,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        num_beams=1,
        early_stopping=True
    )
    
    thread = threading.Thread(target=qwen_model.generate, kwargs=generation_kwargs)
    thread.start()
    
    # 流式返回结果
    full_response = ""
    for new_text in streamer:
        full_response += new_text
        # 清理内容
        cleaned = full_response.replace("system\n", "").replace("user\n", "").replace("assistant\n", "")
        cleaned = cleaned.replace("You are a helpful assistant.", "").strip()
        yield cleaned
    
    thread.join()
    
    # 最终清理
    full_response = full_response.replace("system\n", "").replace("user\n", "").replace("assistant\n", "")
    full_response = full_response.replace("You are a helpful assistant.", "").strip()
    return full_response

def direct_answer(image, question, history=None):
    """非流式生成回答"""
    full_response = ""
    for chunk in direct_answer_stream(image, question, history):
        full_response = chunk
    return full_response

# ==================== 流式生成回答 ====================
def generate_answer_stream(image, question, session_id, use_rag=True, use_history=True):
    """流式生成回答 - 真正的实时输出"""
    history = []
    if use_history:
        history = conv_manager.get_history(session_id)
    
    final_result = ""
    
    # 如果启用RAG且没有图片，尝试使用Agent
    if use_rag and image is None:
        try:
            if history:
                history_text = "\n".join([f"{h['role']}: {h['content']}" for h in history])
                input_text = f"历史对话:\n{history_text}\n\n当前问题: {question}"
            else:
                input_text = question
            
            result = agent_executor.invoke({"messages": [("user", input_text)]})
            
            if isinstance(result, dict):
                if "messages" in result and result["messages"]:
                    last_msg = result["messages"][-1]
                    if isinstance(last_msg, tuple):
                        result = last_msg[1]
                    else:
                        result = str(last_msg)
                elif "output" in result:
                    result = str(result["output"])
                else:
                    result = str(result)
            else:
                result = str(result)
            
            result = result.replace("system\n", "").replace("user\n", "").replace("assistant\n", "").strip()
            
            if len(result) < 10 or "tool" in result.lower() or "function" in result.lower():
                raise ValueError("Agent返回结果不完整")
            
            # 模拟流式输出
            chunk_size = 10
            for i in range(0, len(result), chunk_size):
                yield result[:i + chunk_size]
            yield result
            final_result = result
            
        except Exception as e:
            print(f"Agent调用失败，使用直接回答: {e}")
            # 使用Qwen模型流式生成
            for chunk in direct_answer_stream(image, question, history):
                yield chunk
                final_result = chunk
    else:
        # 有图片时使用Qwen多模态模型流式生成
        for chunk in direct_answer_stream(image, question, history):
            yield chunk
            final_result = chunk
    
    # 保存到对话历史
    if final_result:
        conv_manager.add_turn(session_id, "user", question)
        conv_manager.add_turn(session_id, "assistant", final_result)
    
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

# ==================== Gradio界面 ====================
def build_interface():
    with gr.Blocks(title="文物AI智能问答系统 - LangChain Agent版") as demo:
        gr.Markdown("""
        # 🏺 文物多模态智能问答系统 - LangChain Agent版
        
        ### ✨ 新功能
        - 💬 **多轮对话记忆**：支持上下文连贯的多轮问答
        - ⚡ **流式输出**：实时显示生成内容
        - 🎯 **Agent工具调用**：智能判断是否需要检索知识库
        - 🔍 **RAG增强**：从知识库检索相关信息，回答更准确
        """)
        
        session_state = gr.State(value=None)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📷 文物图片")
                image_input = gr.Image(
                    label="上传或选择文物图片",
                    type="pil",
                    height=350
                )
                
                img_dir = "/data1/nxr/museum_vqa_demo-main/data/images"
                if os.path.exists(img_dir):
                    img_list = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    img_dropdown = gr.Dropdown(
                        choices=[""] + sorted(img_list),
                        label="或选择已有图片",
                        value=""
                    )
                    
                    def on_select_image(img_name):
                        if img_name:
                            return Image.open(os.path.join(img_dir, img_name))
                        return None
                    
                    img_dropdown.change(fn=on_select_image, inputs=img_dropdown, outputs=image_input)
                
                gr.Markdown("### ⚙️ 功能设置")
                with gr.Accordion("高级设置", open=False):
                    use_rag_cb = gr.Checkbox(label="使用RAG知识库（Agent模式）", value=True)
                    use_history_cb = gr.Checkbox(label="使用对话历史", value=True)
                
                with gr.Row():
                    new_session_btn = gr.Button("🆕 新会话", variant="secondary")
                    clear_btn = gr.Button("🗑️ 清空对话", variant="secondary")
                
                session_info = gr.Textbox(
                    label="会话状态",
                    value="点击'新会话'开始对话",
                    interactive=False
                )
            
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="对话历史",
                    height=450
                )
                
                with gr.Row():
                    question_input = gr.Textbox(
                        label="输入你的问题",
                        placeholder="例如：这件文物是什么朝代的？",
                        lines=2,
                        scale=4
                    )
                    submit_btn = gr.Button("🚀 发送", variant="primary", scale=1)
                
                with gr.Row():
                    status_text = gr.Textbox(
                        label="状态",
                        value="就绪",
                        interactive=False,
                        scale=3
                    )
                    tts_btn = gr.Button("🔊 朗读回答", scale=1)
                
                audio_output = gr.Audio(label="语音播报", type="filepath")
        
        def create_session():
            session_id = conv_manager.create_session()
            return session_id, f"✅ 新会话已创建: {session_id[:8]}..."
        
        def clear_chat(session_id):
            if session_id:
                conv_manager.clear(session_id)
            return [], "对话已清空"
        
        def chat_with_image(image, question, history, session_id, use_rag, use_history):
            if history is None:
                history = []
            if history:
                for msg in history:
                    if isinstance(msg, dict) and msg.get("content") is None:
                        msg["content"] = ""
            
            if image is None:
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": "🖼️ 请先上传或选择一张文物图片"})
                yield history, "请先上传图片"
                return
            
            if not question or not question.strip():
                history.append({"role": "user", "content": question if question else ""})
                history.append({"role": "assistant", "content": "❓ 请输入你的问题"})
                yield history, "请输入问题"
                return
            
            if session_id is None:
                session_id = conv_manager.create_session()
                for msg in history:
                    if isinstance(msg, dict) and "role" in msg and "content" in msg:
                        conv_manager.add_turn(session_id, msg["role"], msg["content"])
            
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": ""})
            yield history, "🤔 思考中..."
            
            try:
                response_index = len(history) - 1
                for partial_response in generate_answer_stream(
                    image, question, session_id, use_rag, use_history
                ):
                    history[response_index]["content"] = partial_response
                    yield history, "✍️ 生成中..."
                
                yield history, "✅ 回答完成"
                
            except Exception as e:
                error_msg = f"❌ 生成回答时出错: {str(e)}"
                history[response_index]["content"] = error_msg
                yield history, error_msg
        
        def read_last_answer(history):
            if history and len(history) > 0:
                last_msg = history[-1]
                if isinstance(last_msg, dict) and last_msg.get("role") == "assistant":
                    content = last_msg.get("content", "")
                    if content and not content.startswith("❌"):
                        return text_to_speech(content)
            return None
        
        new_session_btn.click(fn=create_session, outputs=[session_state, session_info])
        
        submit_btn.click(
            fn=chat_with_image,
            inputs=[image_input, question_input, chatbot, session_state, use_rag_cb, use_history_cb],
            outputs=[chatbot, status_text]
        ).then(fn=lambda: "", outputs=[question_input])
        
        clear_btn.click(fn=clear_chat, inputs=[session_state], outputs=[chatbot, status_text])
        
        tts_btn.click(fn=read_last_answer, inputs=[chatbot], outputs=[audio_output])
        
        gr.Markdown("""
        ---
        ### 💡 使用提示
        1. **智能问答**：上传图片后可以直接提问，支持多轮对话
        2. **流式输出**：实时看到AI生成回答的过程
        3. **对话记忆**：开启后会记住之前的对话内容
        4. **Agent模式**：开启后Agent会智能判断是否需要检索知识库
        5. **LangChain架构**：基于LangChain实现，支持工具调用和记忆管理
        """)
    
    return demo

# ==================== 启动 ====================
if __name__ == "__main__":
    demo = build_interface()
    
    ports = [7862, 7865, 8888, 3000, 5000, 8080, 9000]
    for port in ports:
        try:
            demo.queue().launch(
                server_name="0.0.0.0",
                server_port=port,
                share=False,
                theme=gr.themes.Soft()
            )
            print(f"\n✅ 服务启动成功！")
            print(f"🌐 访问地址: http://localhost:{port}")
            break
        except OSError:
            print(f"⚠️ 端口 {port} 被占用，尝试下一个...")
            continue
