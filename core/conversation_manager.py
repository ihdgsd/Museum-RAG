"""
多轮对话记忆管理模块
支持对话历史管理、实体跟踪、话题堆栈、上下文压缩
"""
import time
import json
import hashlib
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime


@dataclass
class ConversationTurn:
    """单轮对话记录"""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: float = field(default_factory=time.time)
    image_id: Optional[str] = None  # 关联的图片ID
    retrieved_knowledge: List[str] = field(default_factory=list)  # 检索到的知识
    entities: List[str] = field(default_factory=list)  # 本轮提取的实体
    
    def to_dict(self) -> Dict:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "image_id": self.image_id,
            "retrieved_knowledge": self.retrieved_knowledge,
            "entities": self.entities
        }


@dataclass
class ConversationSession:
    """对话会话"""
    session_id: str
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    current_image_id: Optional[str] = None
    current_image_path: Optional[str] = None
    history: List[ConversationTurn] = field(default_factory=list)
    extracted_entities: Dict[str, Any] = field(default_factory=dict)
    topic_stack: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "last_active": self.last_active,
            "current_image_id": self.current_image_id,
            "current_image_path": self.current_image_path,
            "history": [turn.to_dict() for turn in self.history],
            "extracted_entities": self.extracted_entities,
            "topic_stack": self.topic_stack
        }


class ConversationManager:
    """
    多轮对话管理器
    
    功能：
    1. 管理多个会话，支持会话创建、获取、清理
    2. 维护对话历史，支持滑动窗口
    3. 实体跟踪，记录对话中提到的关键信息
    4. 话题堆栈，支持话题切换和回溯
    5. 上下文压缩，长对话自动摘要
    """
    
    def __init__(self, max_history: int = 10, session_timeout: int = 3600):
        """
        Args:
            max_history: 保留的最大对话轮数
            session_timeout: 会话超时时间（秒）
        """
        self.sessions: Dict[str, ConversationSession] = {}
        self.max_history = max_history
        self.session_timeout = session_timeout
        
    def create_session(self, image_id: Optional[str] = None, 
                       image_path: Optional[str] = None) -> str:
        """创建新会话"""
        session_id = hashlib.md5(
            f"{time.time()}{image_id}".encode()
        ).hexdigest()[:12]
        
        session = ConversationSession(
            session_id=session_id,
            current_image_id=image_id,
            current_image_path=image_path
        )
        self.sessions[session_id] = session
        return session_id
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """获取会话，同时更新最后活动时间"""
        session = self.sessions.get(session_id)
        if session:
            session.last_active = time.time()
        return session
    
    def add_user_turn(self, session_id: str, question: str, 
                      image_id: Optional[str] = None) -> ConversationTurn:
        """添加用户提问"""
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        
        # 如果切换了图片，更新当前图片
        if image_id and image_id != session.current_image_id:
            session.current_image_id = image_id
            # 图片切换时，可以选择是否清空历史或添加标记
            if session.history:
                session.topic_stack.append(f"切换图片至: {image_id}")
        
        turn = ConversationTurn(
            role="user",
            content=question,
            image_id=session.current_image_id
        )
        session.history.append(turn)
        self._maintain_history(session)
        return turn
    
    def add_assistant_turn(self, session_id: str, answer: str,
                          retrieved_knowledge: List[str] = None,
                          entities: List[str] = None) -> ConversationTurn:
        """添加助手回答"""
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        
        turn = ConversationTurn(
            role="assistant",
            content=answer,
            image_id=session.current_image_id,
            retrieved_knowledge=retrieved_knowledge or [],
            entities=entities or []
        )
        session.history.append(turn)
        
        # 更新实体跟踪
        if entities:
            for entity in entities:
                session.extracted_entities[entity] = {
                    "last_mentioned": time.time(),
                    "mention_count": session.extracted_entities.get(entity, {}).get("mention_count", 0) + 1
                }
        
        self._maintain_history(session)
        return turn
    
    def _maintain_history(self, session: ConversationSession):
        """维护历史记录长度"""
        if len(session.history) > self.max_history * 2:  # user + assistant = 2
            # 保留最近的对话，对更早的进行摘要
            old_turns = session.history[:-self.max_history]
            recent_turns = session.history[-self.max_history:]
            
            # 简单摘要：记录话题变化
            topics = set()
            for turn in old_turns:
                if turn.entities:
                    topics.update(turn.entities)
            
            if topics:
                session.topic_stack.append(f"历史话题: {', '.join(list(topics)[:5])}")
            
            session.history = recent_turns
    
    def build_context_prompt(self, session_id: str, 
                            include_knowledge: bool = True,
                            max_turns: int = 5) -> str:
        """
        构建上下文提示
        
        Args:
            session_id: 会话ID
            include_knowledge: 是否包含检索到的知识
            max_turns: 包含的最大轮数
        """
        session = self.get_session(session_id)
        if not session or not session.history:
            return ""
        
        context_parts = []
        
        # 添加话题堆栈信息
        if session.topic_stack:
            context_parts.append("【话题记录】")
            for topic in session.topic_stack[-3:]:  # 最近3个话题
                context_parts.append(f"- {topic}")
            context_parts.append("")
        
        # 添加实体跟踪信息
        if session.extracted_entities:
            recent_entities = [
                e for e, info in session.extracted_entities.items()
                if time.time() - info["last_mentioned"] < 300  # 5分钟内提到的
            ]
            if recent_entities:
                context_parts.append(f"【已讨论内容】{', '.join(recent_entities)}")
                context_parts.append("")
        
        # 添加对话历史
        context_parts.append("【对话历史】")
        recent_history = session.history[-max_turns*2:]  # 最近N轮
        
        for turn in recent_history:
            role_name = "用户" if turn.role == "user" else "助手"
            context_parts.append(f"{role_name}: {turn.content}")
            
            # 可选：包含检索知识
            if include_knowledge and turn.retrieved_knowledge and turn.role == "assistant":
                context_parts.append(f"  (参考: {', '.join(turn.retrieved_knowledge[:2])})")
        
        return "\n".join(context_parts)
    
    def build_rag_prompt(self, session_id: str, current_question: str,
                        retrieved_knowledge: str) -> str:
        """构建RAG增强的完整提示"""
        context = self.build_context_prompt(session_id)
        
        prompt = f"""你是一位专业的文物专家。请根据以下信息回答用户问题。

{context}

【参考知识】（优先采用这些信息）
{retrieved_knowledge}

【当前问题】
{current_question}

【回答要求】
1. 结合对话历史，理解用户的意图和上下文
2. 优先使用参考知识中的信息
3. 如果用户的问题涉及之前讨论过的内容，请保持一致性
4. 回答要具体、准确、有深度
5. 如果提到了具体文物，尽量给出年代、材质、产地等信息

请回答："""
        return prompt
    
    def clear_session(self, session_id: str):
        """清空会话历史"""
        session = self.get_session(session_id)
        if session:
            session.history.clear()
            session.topic_stack.append(f"{datetime.now().strftime('%H:%M')} 清空对话")
    
    def cleanup_expired_sessions(self):
        """清理过期会话"""
        current_time = time.time()
        expired = [
            sid for sid, session in self.sessions.items()
            if current_time - session.last_active > self.session_timeout
        ]
        for sid in expired:
            del self.sessions[sid]
        return len(expired)
    
    def get_session_stats(self, session_id: str) -> Dict:
        """获取会话统计信息"""
        session = self.get_session(session_id)
        if not session:
            return {}
        
        return {
            "session_id": session_id,
            "total_turns": len(session.history) // 2,
            "duration_minutes": (time.time() - session.created_at) / 60,
            "current_image": session.current_image_id,
            "entities_tracked": len(session.extracted_entities),
            "topics": len(session.topic_stack)
        }
    
    def export_session(self, session_id: str) -> str:
        """导出会话为JSON字符串"""
        session = self.get_session(session_id)
        if not session:
            return "{}"
        return json.dumps(session.to_dict(), ensure_ascii=False, indent=2)


# 全局单例
_conversation_manager = None

def get_conversation_manager(max_history: int = 10) -> ConversationManager:
    """获取全局对话管理器实例"""
    global _conversation_manager
    if _conversation_manager is None:
        _conversation_manager = ConversationManager(max_history=max_history)
    return _conversation_manager
