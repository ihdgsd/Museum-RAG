"""
增强版RAG引擎
集成：多轮对话、图片搜索、流式输出、Reranker重排
"""
import os
import re
import torch
import asyncio
import faiss
import pickle
import numpy as np
from PIL import Image
from typing import List, Dict, Optional, AsyncGenerator, Tuple, Generator
from dataclasses import dataclass

from transformers import (
    Qwen2_5_VLForConditionalGeneration, 
    AutoProcessor,
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sentence_transformers import SentenceTransformer
from qwen_vl_utils import process_vision_info

from .conversation_manager import ConversationManager, get_conversation_manager
from .image_search import ImageSearchEngine, get_image_search_engine


@dataclass
class RetrievedChunk:
    """检索到的知识块"""
    text: str
    score: float
    metadata: Dict
    rerank_score: Optional[float] = None


class EnhancedRAGEngine:
    """
    增强版RAG引擎
    
    功能：
    1. 多轮对话记忆集成
    2. 图片搜索（以图搜图、以文搜图）
    3. 流式输出
    4. Reranker重排
    5. 混合检索（文本+图像）
    """
    
    def __init__(self,
                 qwen_model_path: str = "/data1/nxr/Qwen2.5-VL-7B-Instruct",
                 embedding_model_path: str = None,
                 reranker_model_path: str = None,
                 faiss_index_path: str = None,
                 knowledge_chunks_path: str = None,
                 device: str = None):
        """
        初始化RAG引擎
        
        Args:
            qwen_model_path: Qwen模型路径
            embedding_model_path: 嵌入模型路径
            reranker_model_path: Reranker模型路径
            faiss_index_path: FAISS索引路径
            knowledge_chunks_path: 知识块数据路径
            device: 计算设备
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[RAGEngine] 使用设备: {self.device}")
        
        # 加载Qwen模型
        self._load_qwen(qwen_model_path)
        
        # 加载嵌入模型和知识库
        self._load_knowledge_base(embedding_model_path, faiss_index_path, knowledge_chunks_path)
        
        # 加载Reranker
        self._load_reranker(reranker_model_path)
        
        # 初始化图像搜索
        self.image_search = get_image_search_engine(device=self.device)
        
        # 初始化对话管理器
        self.conv_manager = get_conversation_manager(max_history=10)
        
        print("[RAGEngine] 初始化完成")
    
    def _load_qwen(self, model_path: str):
        """加载Qwen模型"""
        print(f"[RAGEngine] 加载Qwen模型: {model_path}")
        
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else "cpu",
            low_cpu_mem_usage=True
        ).eval()
        
        self.processor = AutoProcessor.from_pretrained(model_path)
        print("[RAGEngine] Qwen模型加载完成")
    
    def _load_knowledge_base(self, model_path: str, index_path: str, chunks_path: str):
        """加载知识库"""
        # 嵌入模型路径
        if model_path is None:
            model_path = "/data1/nxr/museum_vqa_demo-main/models/bge-small-zh-v1.5"
        
        print(f"[RAGEngine] 加载嵌入模型: {model_path}")
        self.embedder = SentenceTransformer(model_path)
        
        # FAISS索引路径
        if index_path is None:
            index_path = "/data1/nxr/museum_vqa_demo-main/artifact_index.faiss"
        if chunks_path is None:
            chunks_path = "/data1/nxr/museum_vqa_demo-main/artifact_chunks.pkl"
        
        print(f"[RAGEngine] 加载知识库索引: {index_path}")
        self.knowledge_index = faiss.read_index(index_path)
        
        with open(chunks_path, 'rb') as f:
            kb_data = pickle.load(f)
        
        self.knowledge_chunks = kb_data['chunks']
        self.knowledge_metadata = kb_data['metadata']
        print(f"[RAGEngine] 知识库加载完成，共 {len(self.knowledge_chunks)} 条知识")
    
    def _load_reranker(self, model_path: str):
        """加载Reranker模型"""
        if model_path is None:
            # 尝试本地路径
            local_paths = [
                "/root/autodl-tmp/Hugging-Face/hub/models--BAAI--bge-reranker-base",
                "/root/autodl-tmp/Hugging-Face/hub/models--BAAI--bge-reranker-large",
                "BAAI/bge-reranker-base"
            ]
            for path in local_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            if model_path is None:
                model_path = "BAAI/bge-reranker-base"
        
        print(f"[RAGEngine] 加载Reranker: {model_path}")
        try:
            self.reranker_tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.reranker_model = AutoModelForSequenceClassification.from_pretrained(model_path)
            self.reranker_model.to(self.device)
            self.reranker_model.eval()
            self.use_reranker = True
            print("[RAGEngine] Reranker加载完成")
        except Exception as e:
            print(f"[RAGEngine] Reranker加载失败: {e}，将不使用重排")
            self.use_reranker = False
    
    def retrieve_knowledge(self, 
                          query: str, 
                          top_k: int = 10,
                          threshold: float = 0.3) -> List[RetrievedChunk]:
        """
        检索相关知识
        
        Args:
            query: 查询文本
            top_k: 检索数量
            threshold: 相似度阈值
            
        Returns:
            检索结果列表
        """
        # 编码查询
        query_vec = self.embedder.encode([query], normalize_embeddings=True)
        
        # FAISS搜索
        scores, indices = self.knowledge_index.search(
            query_vec.astype('float32'), 
            min(top_k * 2, len(self.knowledge_chunks))  # 检索更多用于rerank
        )
        
        # 构建结果
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1 or scores[0][i] < threshold:
                continue
            
            results.append(RetrievedChunk(
                text=self.knowledge_chunks[idx],
                score=float(scores[0][i]),
                metadata=self.knowledge_metadata[idx]
            ))
        
        return results
    
    def rerank(self, 
               query: str, 
               chunks: List[RetrievedChunk],
               top_k: int = 5) -> List[RetrievedChunk]:
        """
        使用Reranker重排结果
        
        Args:
            query: 查询文本
            chunks: 待重排的 chunks
            top_k: 返回数量
            
        Returns:
            重排后的结果
        """
        if not self.use_reranker or len(chunks) <= 1:
            return chunks[:top_k]
        
        # 准备输入
        pairs = [[query, chunk.text] for chunk in chunks]
        
        # 编码
        with torch.no_grad():
            inputs = self.reranker_tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512
            ).to(self.device)
            
            scores = self.reranker_model(**inputs).logits.squeeze(-1)
            rerank_scores = torch.sigmoid(scores).cpu().numpy()
        
        # 更新分数
        for i, chunk in enumerate(chunks):
            chunk.rerank_score = float(rerank_scores[i])
        
        # 按rerank分数排序
        chunks.sort(key=lambda x: x.rerank_score, reverse=True)
        
        return chunks[:top_k]
    
    def search_images(self,
                     query_text: Optional[str] = None,
                     query_image: Optional[Image.Image] = None,
                     top_k: int = 5) -> List[Dict]:
        """
        图片搜索
        
        Args:
            query_text: 文本查询
            query_image: 图像查询
            top_k: 返回数量
            
        Returns:
            搜索结果
        """
        if query_image and query_text:
            return self.image_search.hybrid_search(
                query_text=query_text,
                query_image=query_image,
                top_k=top_k
            )
        elif query_image:
            return self.image_search.search_by_image(query_image, top_k=top_k)
        elif query_text:
            return self.image_search.search_by_text(query_text, top_k=top_k)
        else:
            return []
    
    def format_knowledge(self, chunks: List[RetrievedChunk]) -> str:
        """格式化知识为文本"""
        if not chunks:
            return "（未找到直接相关的文物知识）"
        
        formatted = []
        for i, chunk in enumerate(chunks):
            score_info = f"(相关度: {chunk.rerank_score:.2f})" if chunk.rerank_score else f"(相似度: {chunk.score:.2f})"
            formatted.append(f"[参考资料 {i+1}] {score_info}\n{chunk.text}")
        
        return "\n\n".join(formatted)
    
    def generate_answer(self,
                       image: Image.Image,
                       question: str,
                       session_id: Optional[str] = None,
                       use_rag: bool = True,
                       use_history: bool = True,
                       stream: bool = False) -> Generator[str, None, None]:
        """
        生成回答（支持流式输出）
        
        Args:
            image: 输入图片
            question: 用户问题
            session_id: 会话ID
            use_rag: 是否使用RAG
            use_history: 是否使用对话历史
            stream: 是否流式输出
            
        Yields:
            生成的文本片段
        """
        # 获取或创建会话
        if session_id is None:
            session_id = self.conv_manager.create_session()
        
        session = self.conv_manager.get_session(session_id)
        
        # 添加用户提问
        self.conv_manager.add_user_turn(session_id, question)
        
        # 构建增强提示
        if use_rag:
            # 检索知识
            retrieved = self.retrieve_knowledge(question, top_k=10)
            # Reranker重排
            reranked = self.rerank(question, retrieved, top_k=5)
            knowledge_text = self.format_knowledge(reranked)
            
            if use_history and session.history:
                prompt = self.conv_manager.build_rag_prompt(
                    session_id, question, knowledge_text
                )
            else:
                prompt = f"""你是一位专业的文物专家。请根据以下【参考知识】回答用户问题。

【参考知识】
{knowledge_text}

【用户问题】
{question}

请给出详细、准确的回答："""
            
            retrieved_knowledge = [c.text[:50] + "..." for c in reranked]
        else:
            prompt = question
            retrieved_knowledge = []
        
        # 构建消息
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }]
        
        # 处理输入
        text = self.processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        img_inputs, vid_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=img_inputs,
            videos=vid_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        
        # 生成
        full_answer = ""
        
        if stream:
            # 流式生成
            streamer = self._create_streamer()
            
            generation_kwargs = dict(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                streamer=streamer
            )
            
            # 在后台线程生成
            import threading
            thread = threading.Thread(
                target=self.model.generate,
                kwargs=generation_kwargs
            )
            thread.start()
            
            # yield生成的token
            for text in streamer:
                full_answer += text
                yield text
            
            thread.join()
        else:
            # 非流式生成
            with torch.no_grad():
                if self.device == "cuda":
                    with torch.amp.autocast('cuda'):
                        gen_ids = self.model.generate(
                            **inputs,
                            max_new_tokens=512,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.9
                        )
                else:
                    gen_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=512,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9
                    )
            
            gen_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
            full_answer = self.processor.batch_decode(
                gen_ids, 
                skip_special_tokens=True
            )[0]
            
            yield full_answer
        
        # 提取实体（简单实现）
        entities = self._extract_entities(full_answer)
        
        # 保存助手回答
        self.conv_manager.add_assistant_turn(
            session_id, 
            full_answer,
            retrieved_knowledge=retrieved_knowledge,
            entities=entities
        )
        
        # 清理缓存
        if self.device == "cuda":
            torch.cuda.empty_cache()
    
    def _create_streamer(self):
        """创建文本流生成器"""
        from transformers import TextIteratorStreamer
        return TextIteratorStreamer(
            self.processor.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )
    
    def _extract_entities(self, text: str) -> List[str]:
        """简单实体提取"""
        # 匹配引号内的内容、朝代、材质等
        patterns = [
            r'["""]([^"""]+)["""]',  # 引号内容
            r'[""]([^""]+)[""]',      # 中文引号
            r'(唐朝|宋朝|元朝|明朝|清朝|汉代|唐代|宋代|明代|清代)',  # 朝代
            r'(青铜|陶瓷|玉器|金银|丝绸|木雕|石雕)',  # 材质
        ]
        
        entities = set()
        for pattern in patterns:
            matches = re.findall(pattern, text)
            entities.update(matches)
        
        return list(entities)
    
    def get_conversation_history(self, session_id: str) -> List[Dict]:
        """获取对话历史"""
        session = self.conv_manager.get_session(session_id)
        if not session:
            return []
        return [turn.to_dict() for turn in session.history]
    
    def clear_conversation(self, session_id: str):
        """清空对话"""
        self.conv_manager.clear_session(session_id)
    
    def get_stats(self, session_id: str) -> Dict:
        """获取会话统计"""
        return self.conv_manager.get_session_stats(session_id)


# 全局单例
_rag_engine = None

def get_rag_engine(**kwargs) -> EnhancedRAGEngine:
    """获取全局RAG引擎实例"""
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = EnhancedRAGEngine(**kwargs)
    return _rag_engine
