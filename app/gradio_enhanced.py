"""
增强版Gradio界面
集成：多轮对话、图片搜索、流式输出、Reranker
"""
import os
import sys
import asyncio
import gradio as gr
from PIL import Image
from typing import List, Tuple

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import get_rag_engine, get_image_search_engine
import edge_tts

# 设置环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["GRADIO_TEMP_DIR"] = "/data1/nxr/my_gradio_temp"
os.makedirs("/data1/nxr/my_gradio_temp", exist_ok=True)

# 全局状态
class AppState:
    def __init__(self):
        self.current_session_id = None
        self.rag_engine = None
        self.image_search = None
        self.is_initialized = False
        
    def initialize(self):
        """延迟初始化"""
        if self.is_initialized:
            return
        
        print("🚀 初始化RAG引擎...")
        self.rag_engine = get_rag_engine()
        
        print("📷 初始化图像搜索...")
        self.image_search = get_image_search_engine()
        
        # 尝试加载图像索引
        index_dir = "/data1/nxr/museum_vqa_demo-main/indexes"
        if os.path.exists(os.path.join(index_dir, "image_features.npy")):
            self.image_search.load_index(index_dir)
        else:
            print("⚠️ 图像索引不存在，正在构建...")
            image_dir = "/data1/nxr/museum_vqa_demo-main/data/images"
            self.image_search.build_index(image_dir)
            self.image_search.save_index(index_dir)
        
        self.is_initialized = True
        print("✅ 初始化完成")

app_state = AppState()

# ==================== 语音合成 ====================
async def text_to_speech_async(text: str, voice: str = "zh-CN-XiaoyiNeural") -> str:
    """异步语音合成"""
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

def text_to_speech(text: str) -> str:
    """同步语音合成"""
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(text_to_speech_async(text))
        loop.close()
        return result
    except Exception as e:
        print(f"TTS错误: {e}")
        return None

# ==================== 问答功能 ====================
def create_new_session():
    """创建新会话"""
    app_state.initialize()
    session_id = app_state.rag_engine.conv_manager.create_session()
    app_state.current_session_id = session_id
    return session_id, "✅ 新会话已创建，可以开始对话了"

def chat_with_image(image, question, history, use_rag, use_history, stream_output):
    """
    与图片对话
    
    Args:
        image: 输入图片
        question: 用户问题
        history: 对话历史 (Gradio格式)
        use_rag: 是否使用RAG
        use_history: 是否使用对话历史
        stream_output: 是否流式输出
    """
    app_state.initialize()
    
    if image is None:
        yield history + [[question, "🖼️ 请先上传或选择一张文物图片"]], "请先上传图片"
        return
    
    if not question.strip():
        yield history + [[question, "❓ 请输入你的问题"]], "请输入问题"
        return
    
    # 确保有会话
    if app_state.current_session_id is None:
        create_new_session()
    
    # 添加用户消息到历史
    history = history + [[question, None]]
    yield history, "🤔 思考中..."
    
    try:
        if stream_output:
            # 流式输出
            full_response = ""
            for chunk in app_state.rag_engine.generate_answer(
                image=image,
                question=question,
                session_id=app_state.current_session_id,
                use_rag=use_rag,
                use_history=use_history,
                stream=True
            ):
                full_response += chunk
                # 更新最后一条消息
                history[-1][1] = full_response
                yield history, "✍️ 生成中..."
            
            yield history, "✅ 回答完成"
        else:
            # 非流式输出
            response = ""
            for chunk in app_state.rag_engine.generate_answer(
                image=image,
                question=question,
                session_id=app_state.current_session_id,
                use_rag=use_rag,
                use_history=use_history,
                stream=False
            ):
                response = chunk
            
            history[-1][1] = response
            yield history, "✅ 回答完成"
            
    except Exception as e:
        error_msg = f"❌ 生成回答时出错: {str(e)}"
        history[-1][1] = error_msg
        yield history, error_msg

def clear_chat():
    """清空对话"""
    if app_state.current_session_id:
        app_state.rag_engine.clear_conversation(app_state.current_session_id)
    return [], "对话已清空"

# ==================== 图片搜索功能 ====================
def search_by_text(query_text, top_k):
    """文本搜索图片"""
    app_state.initialize()
    
    if not query_text.strip():
        return [], "请输入搜索关键词"
    
    try:
        results = app_state.image_search.search_by_text(query_text, top_k=top_k)
        
        # 格式化结果
        gallery_images = []
        info_text = f"找到 {len(results)} 个结果:\n\n"
        
        for i, r in enumerate(results):
            img = Image.open(r['path']).convert("RGB")
            gallery_images.append(img)
            info_text += f"{i+1}. {r['filename']} (相似度: {r['score']:.3f})\n"
        
        return gallery_images, info_text
    except Exception as e:
        return [], f"搜索出错: {str(e)}"

def search_by_image(uploaded_image, top_k):
    """以图搜图"""
    app_state.initialize()
    
    if uploaded_image is None:
        return [], "请先上传一张图片"
    
    try:
        results = app_state.image_search.search_by_image(uploaded_image, top_k=top_k)
        
        gallery_images = []
        info_text = f"找到 {len(results)} 个相似结果:\n\n"
        
        for i, r in enumerate(results):
            img = Image.open(r['path']).convert("RGB")
            gallery_images.append(img)
            info_text += f"{i+1}. {r['filename']} (相似度: {r['score']:.3f})\n"
        
        return gallery_images, info_text
    except Exception as e:
        return [], f"搜索出错: {str(e)}"

def hybrid_search(query_text, uploaded_image, text_weight, top_k):
    """图文混合搜索"""
    app_state.initialize()
    
    if not query_text.strip() and uploaded_image is None:
        return [], "请输入文本或上传图片"
    
    try:
        results = app_state.image_search.hybrid_search(
            query_text=query_text if query_text.strip() else None,
            query_image=uploaded_image,
            top_k=top_k,
            text_weight=text_weight
        )
        
        gallery_images = []
        info_text = f"找到 {len(results)} 个结果:\n\n"
        
        for i, r in enumerate(results):
            img = Image.open(r['path']).convert("RGB")
            gallery_images.append(img)
            info_text += f"{i+1}. {r['filename']} (综合得分: {r['score']:.3f}"
            if r.get('text_score'):
                info_text += f", 文本: {r['text_score']:.3f}"
            if r.get('image_score'):
                info_text += f", 图像: {r['image_score']:.3f}"
            info_text += ")\n"
        
        return gallery_images, info_text
    except Exception as e:
        return [], f"搜索出错: {str(e)}"

# ==================== 构建界面 ====================
def build_interface():
    """构建Gradio界面"""
    
    with gr.Blocks(title="文物AI智能问答系统 - 增强版", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🏺 文物多模态智能问答系统 - 增强版
        
        ### ✨ 新功能
        - 💬 **多轮对话记忆**：支持上下文连贯的多轮问答
        - 🔍 **图片搜索**：以图搜图、以文搜图、图文混合搜索
        - ⚡ **流式输出**：实时显示生成内容
        - 🎯 **Reranker重排**：更精准的检索结果
        """)
        
        # 状态显示
        session_state = gr.State(value=None)
        
        with gr.Tab("💬 智能问答"):
            with gr.Row():
                # 左侧：图片和设置
                with gr.Column(scale=1):
                    gr.Markdown("### 📷 文物图片")
                    image_input = gr.Image(
                        label="上传或选择文物图片",
                        type="pil",
                        height=350
                    )
                    
                    # 图片选择下拉框
                    img_dir = "/data1/nxr/museum_vqa_demo-main/data/images"
                    if os.path.exists(img_dir):
                        img_list = [f for f in os.listdir(img_dir) 
                                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                        img_dropdown = gr.Dropdown(
                            choices=[""] + sorted(img_list),
                            label="或选择已有图片",
                            value=""
                        )
                        
                        def on_select_image(img_name):
                            if img_name:
                                return Image.open(os.path.join(img_dir, img_name))
                            return None
                        
                        img_dropdown.change(
                            fn=on_select_image,
                            inputs=img_dropdown,
                            outputs=image_input
                        )
                    
                    gr.Markdown("### ⚙️ 功能设置")
                    with gr.Accordion("高级设置", open=False):
                        use_rag_cb = gr.Checkbox(
                            label="使用RAG知识库",
                            value=True
                        )
                        use_history_cb = gr.Checkbox(
                            label="使用对话历史",
                            value=True
                        )
                        stream_cb = gr.Checkbox(
                            label="流式输出",
                            value=True
                        )
                    
                    with gr.Row():
                        new_session_btn = gr.Button("🆕 新会话", variant="secondary")
                        clear_btn = gr.Button("🗑️ 清空对话", variant="secondary")
                    
                    session_info = gr.Textbox(
                        label="会话状态",
                        value="点击'新会话'开始对话",
                        interactive=False
                    )
                
                # 右侧：对话区
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(
                        label="对话历史",
                        height=450,
                        bubble_full_width=False
                    )
                    
                    with gr.Row():
                        question_input = gr.Textbox(
                            label="输入你的问题",
                            placeholder="例如：这件文物是什么朝代的？它有什么历史背景？",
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
            
            # 事件绑定
            new_session_btn.click(
                fn=create_new_session,
                outputs=[session_state, session_info]
            )
            
            submit_btn.click(
                fn=chat_with_image,
                inputs=[image_input, question_input, chatbot, 
                       use_rag_cb, use_history_cb, stream_cb],
                outputs=[chatbot, status_text]
            )
            
            clear_btn.click(
                fn=clear_chat,
                outputs=[chatbot, status_text]
            )
            
            # 朗读功能
            def read_last_answer(history):
                if history and history[-1][1]:
                    return text_to_speech(history[-1][1])
                return None
            
            tts_btn.click(
                fn=read_last_answer,
                inputs=[chatbot],
                outputs=audio_output
            )
        
        with gr.Tab("🔍 图片搜索"):
            gr.Markdown("""
            ### 图片搜索功能
            支持以图搜图、以文搜图、图文混合搜索
            """)
            
            with gr.Row():
                # 搜索输入区
                with gr.Column(scale=1):
                    search_text = gr.Textbox(
                        label="搜索关键词",
                        placeholder="输入描述性文字，如：青铜器、唐代、佛像...",
                        lines=2
                    )
                    search_image = gr.Image(
                        label="搜索图片（可选）",
                        type="pil",
                        height=250
                    )
                    
                    with gr.Accordion("高级设置", open=False):
                        text_weight_slider = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.5,
                            step=0.1,
                            label="文本权重（0=纯图像，1=纯文本）"
                        )
                        top_k_slider = gr.Slider(
                            minimum=1,
                            maximum=20,
                            value=5,
                            step=1,
                            label="返回结果数量"
                        )
                    
                    with gr.Row():
                        text_search_btn = gr.Button("🔤 文本搜索", variant="primary")
                        image_search_btn = gr.Button("🖼️ 以图搜图", variant="primary")
                        hybrid_search_btn = gr.Button("🔀 混合搜索", variant="primary")
                
                # 搜索结果区
                with gr.Column(scale=2):
                    search_gallery = gr.Gallery(
                        label="搜索结果",
                        columns=3,
                        rows=2,
                        height=400
                    )
                    search_info = gr.Textbox(
                        label="搜索信息",
                        lines=8,
                        interactive=False
                    )
            
            # 事件绑定
            text_search_btn.click(
                fn=search_by_text,
                inputs=[search_text, top_k_slider],
                outputs=[search_gallery, search_info]
            )
            
            image_search_btn.click(
                fn=search_by_image,
                inputs=[search_image, top_k_slider],
                outputs=[search_gallery, search_info]
            )
            
            hybrid_search_btn.click(
                fn=hybrid_search,
                inputs=[search_text, search_image, text_weight_slider, top_k_slider],
                outputs=[search_gallery, search_info]
            )
        
        with gr.Tab("📚 知识库管理"):
            gr.Markdown("""
            ### 知识库状态
            查看当前加载的知识库和模型信息
            """)
            
            def get_system_info():
                info = []
                info.append("=== 系统状态 ===")
                
                if app_state.is_initialized:
                    info.append(f"✅ RAG引擎: 已初始化")
                    info.append(f"✅ 图像搜索: 已初始化")
                    info.append(f"📚 知识库条目: {len(app_state.rag_engine.knowledge_chunks)}")
                    info.append(f"🖼️ 图像索引: {len(app_state.image_search.image_paths)} 张")
                    
                    if app_state.current_session_id:
                        stats = app_state.rag_engine.get_stats(app_state.current_session_id)
                        info.append(f"\n=== 当前会话 ===")
                        info.append(f"会话ID: {stats.get('session_id', 'N/A')}")
                        info.append(f"对话轮数: {stats.get('total_turns', 0)}")
                        info.append(f"会话时长: {stats.get('duration_minutes', 0):.1f} 分钟")
                else:
                    info.append("⏳ 系统未初始化，首次使用时会自动加载")
                
                return "\n".join(info)
            
            info_btn = gr.Button("🔄 刷新状态")
            info_output = gr.Textbox(
                label="系统信息",
                lines=15,
                interactive=False
            )
            
            info_btn.click(fn=get_system_info, outputs=info_output)
        
        gr.Markdown("""
        ---
        ### 💡 使用提示
        1. **智能问答**：上传图片后可以直接提问，支持多轮对话
        2. **图片搜索**：可以使用文字描述搜索相似文物，或上传图片找相似
        3. **流式输出**：开启后可以看到AI实时生成回答的过程
        4. **对话记忆**：开启后会记住之前的对话内容，回答更连贯
        """)
    
    return demo

# ==================== 启动 ====================
if __name__ == "__main__":
    demo = build_interface()
    
    # 自动找空闲端口
    ports = [7862, 7865, 8888, 3000, 5000, 8080, 9000]
    for port in ports:
        try:
            demo.queue().launch(
                server_name="0.0.0.0",
                server_port=port,
                share=False
            )
            print(f"\n✅ 服务启动成功！")
            print(f"🌐 访问地址: http://localhost:{port}")
            break
        except OSError:
            print(f"⚠️ 端口 {port} 被占用，尝试下一个...")
            continue
