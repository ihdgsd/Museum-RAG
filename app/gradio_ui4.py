import os
# 调试环境变量（放在最前面）
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['TORCH_USE_CUDA_DSA'] = '1'
os.environ["GRADIO_TEMP_DIR"] = "/data1/nxr/my_gradio_temp"
os.makedirs("/data1/nxr/my_gradio_temp", exist_ok=True)

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
import gradio as gr
import edge_tts
import asyncio

# ===================== 1. 本地 Qwen 模型路径 =====================
MODEL_PATH = "/data1/nxr/Qwen2.5-VL-7B-Instruct"

# ===================== 2. 检查设备并加载模型 =====================
def get_device():
    """检查并返回可用的设备"""
    if torch.cuda.is_available():
        # 检查是否真的支持当前 GPU
        try:
            test_tensor = torch.tensor([1.0]).cuda()
            del test_tensor
            print("✅ GPU 可用，将使用 GPU 加速")
            return "cuda"
        except:
            print("⚠️  GPU 检测到但无法使用，回退到 CPU")
            return "cpu"
    else:
        print("ℹ️  未检测到可用的 GPU，将使用 CPU 推理（速度较慢）")
        return "cpu"

# 检查设备
DEVICE = get_device()
print(f"📱 使用设备: {DEVICE}")

# 根据设备选择合适的 dtype
if DEVICE == "cuda":
    torch_dtype = torch.float16
    print("📦 使用 float16 精度（半精度）")
else:
    torch_dtype = torch.float32
    print("📦 使用 float32 精度（全精度，CPU 模式）")

# 加载模型
print("正在加载模型，请稍候...（首次加载可能需要几分钟）")
try:
    # 尝试加载模型
    if DEVICE == "cuda":
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch_dtype,
            device_map="auto",
            low_cpu_mem_usage=True
        ).eval()
    else:
        # CPU 模式：不使用 device_map="auto"，明确指定 CPU
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch_dtype,
            device_map="cpu",
            low_cpu_mem_usage=True
        ).eval()
    print("✅ 模型加载完成")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    print("请检查模型路径是否正确:")
    print(f"   {MODEL_PATH}")
    exit(1)

# 加载处理器
processor = AutoProcessor.from_pretrained(MODEL_PATH)

# ===================== 3. 文物图片目录 =====================
IMG_DIR = "/data1/nxr/museum_vqa_demo-main/data/images"
if os.path.exists(IMG_DIR):
    img_list = [f for f in os.listdir(IMG_DIR)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    print(f"📷 找到 {len(img_list)} 张图片")
else:
    print(f"⚠️  图片目录不存在: {IMG_DIR}")
    img_list = []

# ===================== 4. 核心：Qwen 看图问答（支持 CPU/GPU）=====================
def qwen_real_answer(image: Image.Image, user_question: str):
    if not user_question.strip():
        return "请输入你的问题，例如：这件文物叫什么、什么年代、材质是什么"
    if image is None:
        return "请先选择/上传一张文物图片"

    print(f"🤔 处理问题: {user_question[:50]}...")
    print(f"💻 使用设备: {DEVICE}")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_question}
            ]
        }
    ]
    
    # 处理输入
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    img_inputs, vid_inputs = process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=img_inputs,
        videos=vid_inputs,
        padding=True,
        return_tensors="pt"
    )
    
    # 移动到对应设备
    if DEVICE == "cuda":
        inputs = inputs.to("cuda")
    
    # 推理
    with torch.no_grad():
        # 只有 GPU 才使用混合精度加速
        if DEVICE == "cuda":
            with torch.amp.autocast('cuda'):
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=processor.tokenizer.pad_token_id,
                    eos_token_id=processor.tokenizer.eos_token_id
                )
        else:
            # CPU 推理（去掉混合精度）
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id
            )
    
    # 解码输出
    gen_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
    res = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
    
    # 清理 GPU 缓存（仅在 GPU 模式下）
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    
    print(f"✅ 回答生成完成，长度: {len(res)} 字符")
    return res

# 下拉切换图片
def select_img(img_name):
    if not img_name:
        return None
    img_path = os.path.join(IMG_DIR, img_name)
    try:
        return Image.open(img_path).convert("RGB")
    except Exception as e:
        print(f"❌ 加载图片失败: {e}")
        return None

# TTS 语音朗读回答
async def text_to_speech_async(text):
    if not text or text in ["请输入你的问题...", "请先选择/上传一张文物图片"]:
        return None
    try:
        tts = edge_tts.Communicate(text, voice="zh-CN-XiaoyiNeural")
        save_path = "/data1/nxr/museum_vqa_demo-main/temp_answer.mp3"
        await tts.save(save_path)
        return save_path
    except Exception as e:
        print(f"TTS 异步错误: {e}")
        return None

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

def get_answer(drop_pil, upload_pil, q):
    use_img = upload_pil if upload_pil is not None else drop_pil
    return qwen_real_answer(use_img, q)

# ===================== 5. Gradio 界面 =====================
with gr.Blocks(title="文物AI实时问答｜Qwen2.5-VL本地部署") as demo:
    # 显示当前运行模式
    mode_text = "🚀 GPU 加速模式" if DEVICE == "cuda" else "💻 CPU 模式（推理速度较慢）"
    gr.Markdown(f"""
    ## 🏺 文物多模态智能问答｜本地Qwen实时交互
    - **当前模式**: {mode_text}
    - 下拉选择文物 / 自行上传图片
    - 下方输入任意问题，AI现场看图回答
    - *注意: CPU 模式下每个问题可能需要 30-60 秒响应*
    """)

    with gr.Row():
        # 左侧：图片区
        with gr.Column(scale=1):
            if img_list:
                drop_img = gr.Dropdown(label="选择馆藏文物", choices=img_list)
            else:
                drop_img = gr.Dropdown(label="选择馆藏文物", choices=["无可用图片"])
            img_show = gr.Image(label="文物图像", type="pil", height=400)
            upload_img = gr.Image(label="或自行上传文物照片", type="pil", height=400)

        # 右侧：问答区
        with gr.Column(scale=2):
            user_q = gr.Textbox(
                label="自由提问（随便问：名称/年代/材质/历史/产地）",
                placeholder="例：这件文物叫什么？产自哪里？是什么朝代？",
                lines=3
            )
            ai_ans = gr.Textbox(label="Qwen 实时回答", lines=10)
            with gr.Row():
                btn_ask = gr.Button("🤖 发送提问", variant="primary")
                btn_read = gr.Button("🔊 朗读回答")
            audio_out = gr.Audio(label="语音播报", type="filepath")

    # 绑定事件
    if img_list:
        drop_img.change(fn=select_img, inputs=drop_img, outputs=img_show)
    btn_ask.click(
        fn=get_answer,
        inputs=[img_show, upload_img, user_q],
        outputs=ai_ans
    )
    btn_read.click(fn=text_to_speech, inputs=ai_ans, outputs=audio_out)

if __name__ == "__main__":
    # 自动找空闲端口
    ports = [7862, 7865, 8888, 3000, 5000, 8080, 9000]
    print("🔍 正在寻找可用端口...")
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