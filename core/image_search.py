"""
图片搜索模块
支持以图搜图、图文混合搜索
使用CLIP提取图像特征，FAISS构建图像索引
"""
import os
import pickle
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple, Optional, Union
import torch
from transformers import CLIPProcessor, CLIPModel


class ImageSearchEngine:
    """
    图像搜索引擎
    
    功能：
    1. 以图搜图：上传图片，找到相似的文物
    2. 图文混合搜索：结合文本和图像特征
    3. 图像特征提取：使用CLIP模型
    4. 相似度计算：支持余弦相似度、欧氏距离
    """
    
    def __init__(self, 
                 clip_model_path: str = None,
                 device: str = None):
        """
        Args:
            clip_model_path: CLIP模型路径，None则尝试自动加载
            device: 计算设备，None则自动选择
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ImageSearch] 使用设备: {self.device}")
        
        # 加载CLIP模型
        self.clip_model = None
        self.clip_processor = None
        self._load_clip_model(clip_model_path)
        
        # 图像索引
        self.image_paths: List[str] = []
        self.image_features: Optional[np.ndarray] = None
        self.image_metadata: List[Dict] = []
        
    def _load_clip_model(self, model_path: str = None):
        """加载CLIP模型"""
        # 尝试多个可能的路径
        possible_paths = [
            model_path,
            "/root/autodl-tmp/Hugging-Face/hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
            "openai/clip-vit-base-patch32",
        ]
        
        for path in possible_paths:
            if path is None:
                continue
            try:
                print(f"[ImageSearch] 尝试加载CLIP模型: {path}")
                self.clip_model = CLIPModel.from_pretrained(path).to(self.device)
                self.clip_processor = CLIPProcessor.from_pretrained(path)
                self.clip_model.eval()
                print(f"[ImageSearch] CLIP模型加载成功")
                return
            except Exception as e:
                print(f"[ImageSearch] 加载失败: {e}")
                continue
        
        print("[ImageSearch] 警告：无法加载CLIP模型，图片搜索功能将不可用")
    
    def is_available(self) -> bool:
        """检查搜索引擎是否可用"""
        return self.clip_model is not None
    
    def extract_image_features(self, images: Union[Image.Image, List[Image.Image]]) -> np.ndarray:
        """
        提取图像特征向量
        
        Args:
            images: 单张图片或图片列表
            
        Returns:
            特征向量 (N, 512)
        """
        if not self.is_available():
            raise RuntimeError("CLIP模型未加载")
        
        if isinstance(images, Image.Image):
            images = [images]
        
        # 预处理
        inputs = self.clip_processor(
            images=images,
            return_tensors="pt",
            padding=True
        ).to(self.device)
        
        # 提取特征
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs)
            # 归一化
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()
    
    def extract_text_features(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        提取文本特征向量
        
        Args:
            texts: 单个文本或文本列表
            
        Returns:
            特征向量 (N, 512)
        """
        if not self.is_available():
            raise RuntimeError("CLIP模型未加载")
        
        if isinstance(texts, str):
            texts = [texts]
        
        # 预处理
        inputs = self.clip_processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)
        
        # 提取特征
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
            # 归一化
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features.cpu().numpy()
    
    def build_index(self, image_dir: str, metadata_file: str = None):
        """
        构建图像索引
        
        Args:
            image_dir: 图片目录
            metadata_file: 元数据文件路径（可选）
        """
        if not self.is_available():
            print("[ImageSearch] 错误：CLIP模型未加载，无法构建索引")
            return
        
        print(f"[ImageSearch] 构建图像索引: {image_dir}")
        
        # 收集图片
        valid_exts = ('.jpg', '.jpeg', '.png', '.webp')
        image_files = [
            f for f in os.listdir(image_dir)
            if f.lower().endswith(valid_exts)
        ]
        image_files.sort()
        
        print(f"[ImageSearch] 找到 {len(image_files)} 张图片")
        
        # 提取特征
        all_features = []
        self.image_paths = []
        self.image_metadata = []
        
        batch_size = 8
        for i in range(0, len(image_files), batch_size):
            batch_files = image_files[i:i+batch_size]
            batch_images = []
            batch_paths = []
            
            for fname in batch_files:
                img_path = os.path.join(image_dir, fname)
                try:
                    img = Image.open(img_path).convert("RGB")
                    batch_images.append(img)
                    batch_paths.append(img_path)
                except Exception as e:
                    print(f"[ImageSearch] 加载图片失败 {fname}: {e}")
                    continue
            
            if batch_images:
                features = self.extract_image_features(batch_images)
                all_features.append(features)
                self.image_paths.extend(batch_paths)
                
                # 添加元数据
                for path in batch_paths:
                    self.image_metadata.append({
                        "path": path,
                        "filename": os.path.basename(path),
                        "size": os.path.getsize(path)
                    })
            
            if (i // batch_size + 1) % 10 == 0:
                print(f"[ImageSearch] 已处理 {min(i+batch_size, len(image_files))}/{len(image_files)}")
        
        if all_features:
            self.image_features = np.vstack(all_features)
            print(f"[ImageSearch] 索引构建完成，共 {len(self.image_paths)} 张图片，特征维度 {self.image_features.shape}")
        else:
            print("[ImageSearch] 警告：没有成功加载任何图片")
    
    def save_index(self, save_dir: str):
        """保存索引到磁盘"""
        if self.image_features is None:
            print("[ImageSearch] 错误：没有可保存的索引")
            return
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存特征
        np.save(os.path.join(save_dir, "image_features.npy"), self.image_features)
        
        # 保存路径和元数据
        with open(os.path.join(save_dir, "image_index.pkl"), "wb") as f:
            pickle.dump({
                "paths": self.image_paths,
                "metadata": self.image_metadata
            }, f)
        
        print(f"[ImageSearch] 索引已保存到: {save_dir}")
    
    def load_index(self, save_dir: str):
        """从磁盘加载索引"""
        # 加载特征
        features_path = os.path.join(save_dir, "image_features.npy")
        if not os.path.exists(features_path):
            print(f"[ImageSearch] 错误：索引文件不存在 {features_path}")
            return False
        
        self.image_features = np.load(features_path)
        
        # 加载路径和元数据
        index_path = os.path.join(save_dir, "image_index.pkl")
        with open(index_path, "rb") as f:
            data = pickle.load(f)
            self.image_paths = data["paths"]
            self.image_metadata = data["metadata"]
        
        print(f"[ImageSearch] 索引加载完成，共 {len(self.image_paths)} 张图片")
        return True
    
    def search_by_image(self, 
                       query_image: Image.Image,
                       top_k: int = 5,
                       threshold: float = 0.0) -> List[Dict]:
        """
        以图搜图
        
        Args:
            query_image: 查询图片
            top_k: 返回结果数量
            threshold: 相似度阈值
            
        Returns:
            搜索结果列表
        """
        if not self.is_available():
            return []
        
        if self.image_features is None:
            raise ValueError("索引未构建，请先调用 build_index 或 load_index")
        
        # 提取查询图片特征
        query_features = self.extract_image_features(query_image)
        
        # 计算相似度
        similarities = np.dot(self.image_features, query_features.T).flatten()
        
        # 获取top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score < threshold:
                continue
            
            results.append({
                "path": self.image_paths[idx],
                "filename": os.path.basename(self.image_paths[idx]),
                "score": score,
                "metadata": self.image_metadata[idx]
            })
        
        return results
    
    def search_by_text(self,
                      query_text: str,
                      top_k: int = 5,
                      threshold: float = 0.0) -> List[Dict]:
        """
        以文搜图
        
        Args:
            query_text: 查询文本
            top_k: 返回结果数量
            threshold: 相似度阈值
            
        Returns:
            搜索结果列表
        """
        if not self.is_available():
            return []
        
        if self.image_features is None:
            raise ValueError("索引未构建，请先调用 build_index 或 load_index")
        
        # 提取文本特征
        text_features = self.extract_text_features(query_text)
        
        # 计算相似度
        similarities = np.dot(self.image_features, text_features.T).flatten()
        
        # 获取top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score < threshold:
                continue
            
            results.append({
                "path": self.image_paths[idx],
                "filename": os.path.basename(self.image_paths[idx]),
                "score": score,
                "metadata": self.image_metadata[idx]
            })
        
        return results
    
    def hybrid_search(self,
                     query_text: Optional[str] = None,
                     query_image: Optional[Image.Image] = None,
                     top_k: int = 5,
                     text_weight: float = 0.5) -> List[Dict]:
        """
        图文混合搜索
        
        Args:
            query_text: 查询文本（可选）
            query_image: 查询图片（可选）
            top_k: 返回结果数量
            text_weight: 文本权重 (0-1)，1表示纯文本，0表示纯图像
            
        Returns:
            搜索结果列表
        """
        if not self.is_available():
            return []
        
        if self.image_features is None:
            raise ValueError("索引未构建，请先调用 build_index 或 load_index")
        
        if query_text is None and query_image is None:
            raise ValueError("必须提供 query_text 或 query_image 之一")
        
        # 计算文本相似度
        if query_text:
            text_features = self.extract_text_features(query_text)
            text_sim = np.dot(self.image_features, text_features.T).flatten()
        else:
            text_sim = np.zeros(len(self.image_paths))
            text_weight = 0
        
        # 计算图像相似度
        if query_image:
            image_features = self.extract_image_features(query_image)
            image_sim = np.dot(self.image_features, image_features.T).flatten()
        else:
            image_sim = np.zeros(len(self.image_paths))
            text_weight = 1
        
        # 加权融合
        final_sim = text_weight * text_sim + (1 - text_weight) * image_sim
        
        # 获取top-k
        top_indices = np.argsort(final_sim)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "path": self.image_paths[idx],
                "filename": os.path.basename(self.image_paths[idx]),
                "score": float(final_sim[idx]),
                "text_score": float(text_sim[idx]) if query_text else None,
                "image_score": float(image_sim[idx]) if query_image else None,
                "metadata": self.image_metadata[idx]
            })
        
        return results
    
    def get_similar_images(self, image_path: str, top_k: int = 5) -> List[Dict]:
        """获取与指定图片相似的图片"""
        if not self.is_available():
            return []
        
        if image_path not in self.image_paths:
            # 加载图片并搜索
            img = Image.open(image_path).convert("RGB")
            return self.search_by_image(img, top_k=top_k)
        
        # 直接从索引中获取
        idx = self.image_paths.index(image_path)
        query_features = self.image_features[idx:idx+1]
        
        similarities = np.dot(self.image_features, query_features.T).flatten()
        top_indices = np.argsort(similarities)[::-1][1:top_k+1]  # 排除自己
        
        results = []
        for i in top_indices:
            results.append({
                "path": self.image_paths[i],
                "filename": os.path.basename(self.image_paths[i]),
                "score": float(similarities[i]),
                "metadata": self.image_metadata[i]
            })
        
        return results


# 全局单例
_image_search_engine = None

def get_image_search_engine(clip_model_path: str = None, 
                            device: str = None) -> ImageSearchEngine:
    """获取全局图像搜索引擎实例"""
    global _image_search_engine
    if _image_search_engine is None:
        _image_search_engine = ImageSearchEngine(clip_model_path, device)
    return _image_search_engine


if __name__ == "__main__":
    # 测试代码
    engine = get_image_search_engine()
    
    if not engine.is_available():
        print("CLIP模型不可用，跳过测试")
        exit(1)
    
    # 构建索引
    image_dir = "/data1/nxr/museum_vqa_demo-main/data/images"
    engine.build_index(image_dir)
    
    # 保存索引
    engine.save_index("/data1/nxr/museum_vqa_demo-main/indexes")
    
    # 测试以图搜图
    test_img = Image.open(os.path.join(image_dir, "1.jpg"))
    results = engine.search_by_image(test_img, top_k=3)
    print("\n以图搜图结果:")
    for r in results:
        print(f"  {r['filename']}: {r['score']:.3f}")
