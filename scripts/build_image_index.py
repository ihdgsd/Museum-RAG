"""
构建图像索引脚本
使用CLIP提取图像特征并保存索引
"""
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import get_image_search_engine


def main():
    print("=" * 60)
    print("构建图像索引")
    print("=" * 60)
    
    # 配置
    image_dir = "/data1/nxr/museum_vqa_demo-main/data/images"
    index_save_dir = "/data1/nxr/museum_vqa_demo-main/indexes"
    
    # 检查目录
    if not os.path.exists(image_dir):
        print(f"❌ 图片目录不存在: {image_dir}")
        return
    
    # 初始化图像搜索引擎
    print("\n🚀 初始化图像搜索引擎...")
    engine = get_image_search_engine()
    
    # 构建索引
    print(f"\n📷 从 {image_dir} 构建索引...")
    engine.build_index(image_dir)
    
    # 保存索引
    print(f"\n💾 保存索引到 {index_save_dir}...")
    engine.save_index(index_save_dir)
    
    print("\n" + "=" * 60)
    print("✅ 索引构建完成！")
    print(f"📊 共索引 {len(engine.image_paths)} 张图片")
    print(f"🔢 特征维度: {engine.image_features.shape}")
    print("=" * 60)
    
    # 测试搜索
    print("\n🧪 测试搜索...")
    test_queries = [
        "青铜器",
        "佛像",
        "唐代文物"
    ]
    
    for query in test_queries:
        print(f"\n搜索: '{query}'")
        results = engine.search_by_text(query, top_k=3)
        for i, r in enumerate(results):
            print(f"  {i+1}. {r['filename']} (相似度: {r['score']:.3f})")


if __name__ == "__main__":
    main()
