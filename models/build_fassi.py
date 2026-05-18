import json
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ==================== 配置 ====================
JSON_PATH = "data/qa_results.json"  # 你的 JSON 文件路径
FAISS_INDEX_PATH = "artifact_index.faiss"
CHUNKS_PATH = "artifact_chunks.pkl"
# 修改为本地模型路径
EMBEDDING_MODEL = "/data1/nxr/museum_vqa_demo-main/models/bge-small-zh-v1.5"

def load_and_prepare_data(json_path):
    """加载 JSON 并提取所有文本片段"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    chunks = []  # 存储文本片段
    metadata = []  # 存储对应的图片ID和来源信息
    
    for item in tqdm(data, desc="处理文物数据"):
        image_id = item.get("image_id", "unknown")
        
        # 1. 添加 description
        if item.get("description"):
            chunks.append(f"【图像描述】{item['description']}")
            metadata.append({"image_id": image_id, "type": "description", "text": item['description']})
        
        # 2. 添加 knowledge
        if item.get("knowledge"):
            chunks.append(f"【文物知识】{item['knowledge']}")
            metadata.append({"image_id": image_id, "type": "knowledge", "text": item['knowledge']})
        
        # 3. 添加 QA pairs
        for qa in item.get("qa_pairs", []):
            question = qa.get("question", "")
            answer = qa.get("answer", "")
            if question and answer:
                # 一个问题-答案对作为一个片段
                qa_text = f"【问答】问：{question}\n答：{answer}"
                chunks.append(qa_text)
                metadata.append({
                    "image_id": image_id, 
                    "type": "qa", 
                    "question": question, 
                    "answer": answer
                })
    
    print(f"✅ 共提取 {len(chunks)} 个文本片段")
    return chunks, metadata

def build_faiss_index(chunks):
    """构建 Faiss 向量索引"""
    print(f"🚀 正在加载嵌入模型: {EMBEDDING_MODEL}")
    # 使用本地模型路径
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    print("📊 正在生成向量...")
    vectors = model.encode(chunks, normalize_embeddings=True, show_progress_bar=True)
    
    dimension = vectors.shape[1]
    print(f"📐 向量维度: {dimension}")
    
    # 创建内积索引（余弦相似度）
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors.astype('float32'))
    
    print(f"✅ Faiss 索引构建完成，共 {index.ntotal} 条向量")
    return index, vectors, model

def save_knowledge_base(index, chunks, metadata, model):
    """保存知识库到本地"""
    # 保存 Faiss 索引
    faiss.write_index(index, FAISS_INDEX_PATH)
    
    # 保存文本块和元数据
    with open(CHUNKS_PATH, 'wb') as f:
        pickle.dump({
            'chunks': chunks,
            'metadata': metadata
        }, f)
    
    print(f"💾 知识库已保存:")
    print(f"   - Faiss 索引: {FAISS_INDEX_PATH}")
    print(f"   - 文本数据: {CHUNKS_PATH}")

def test_search(query, top_k=3):
    """测试检索功能"""
    # 加载已有知识库
    index = faiss.read_index(FAISS_INDEX_PATH)
    with open(CHUNKS_PATH, 'rb') as f:
        data = pickle.load(f)
    
    # 使用本地模型
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # 检索
    query_vec = model.encode([query], normalize_embeddings=True)
    scores, indices = index.search(query_vec.astype('float32'), top_k)
    
    print(f"\n🔍 查询: {query}")
    print("-" * 50)
    for i, idx in enumerate(indices[0]):
        if idx != -1:
            print(f"结果 {i+1} (相似度: {scores[0][i]:.3f})")
            print(f"   {data['chunks'][idx][:200]}...")
            print(f"   来源: {data['metadata'][idx]}")
            print()

if __name__ == "__main__":
    # 1. 加载数据
    chunks, metadata = load_and_prepare_data(JSON_PATH)
    
    # 2. 构建索引
    index, vectors, model = build_faiss_index(chunks)
    
    # 3. 保存知识库
    save_knowledge_base(index, chunks, metadata, model)
    
    # 4. 测试
    test_search("这是什么时期的文物？")
    test_search("这件文物是什么材质？")
    test_search("青花瓷")