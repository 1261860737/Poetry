import os
import json
from tqdm import tqdm

# === 1. 路径配置 ===
# 这里改成你存放原始数据的根目录
source_root = "/root/autodl-tmp/Poetry/Data/train-data" 
# 输出文件路径
output_file = "/root/autodl-tmp/Poetry/LLaMA-Factory/data/poetry_cot_train.json"

# === 2. 定义新的 CoT 格式化函数 ===
def format_cot_output(item):
    # 提取字段，防止字段缺失报错
    title = item.get("title", "未知标题")
    keywords = item.get("keywords", {})
    translation = item.get("trans", "暂无翻译")
    emotion = item.get("emotion", "未标注")
    
    # 格式化关键词字符串 (用于思维链展示)
    keywords_str = ""
    for k, v in keywords.items():
        keywords_str += f"- **{k}**：{v}\n"
    
    # 构建思维链 (Chain of Thought)
    # 注意：这里模拟了专家的思考过程
    thinking_process = f"""作为古诗词鉴赏专家，我将从词义、译文、情感三个维度对《{title}》进行深度解析：

1. **词语与典故解构**：
   首先，我们需要理解词中涉及的典故和生僻词，这是理解全词的基础。
{keywords_str}
2. **全词白话意译**：
   在理解词义的基础上，将整首词翻译为现代汉语，还原其意境：
   > {translation}

3. **情感与主旨研判**：
   综合全词意象（如"{list(keywords.keys())[0] if keywords else '意象'}"等），本词的核心情感基调为：
   **{emotion}**。

4. **最终标准输出**：
```json
{{
    "title": "{title}",
    "keywords": {json.dumps(keywords, ensure_ascii=False)},
    "translation": "{translation}",
    "emotion": "{emotion}"
}}
```"""
    return thinking_process

# === 3. 主处理循环 ===
merged_data = []
print("正在根据你的数据构建 CoT 训练集...")

# 遍历目录
for root, dirs, files in os.walk(source_root):
    for file in files:
        if file.endswith(".json"):
            file_path = os.path.join(root, file)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    # 你的数据可能是列表包含多个对象，也可能直接是一个对象
                    # 根据你提供的样本，假设它是列表格式 [ {...}, {...} ]
                    raw_data = json.load(f)
                    
                    # 兼容性处理：如果读进来是 dict 就转成 list 处理
                    if isinstance(raw_data, dict):
                        raw_data = [raw_data]
                        
                    for item in raw_data:
                        # 略过数据不完整的条目
                        if "content" not in item: 
                            continue

                        # 构建 LLaMA-Factory 需要的数据对
                        merged_data.append({
                            # System Prompt / Instruction: 告诉模型它要干什么
                            "instruction": "请对给定的古诗词进行深度赏析。要求先解释关键生僻词与典故，然后提供全文翻译，最后总结情感主旨，并以 JSON 格式输出。",
                            
                            # Input: 题目、作者（如果有）、内容
                            "input": f"【标题】{item.get('title')}\n【内容】{item.get('content')}",
                            
                            # Output: 我们生成的思维链
                            "output": format_cot_output(item)
                        })
                        
            except Exception as e:
                print(f"读取文件出错 {file_path}: {e}")

# === 4. 保存结果 ===
print(f"正在保存 {len(merged_data)} 条数据到 {output_file} ...")
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(merged_data, f, ensure_ascii=False, indent=2)

print("✅ 处理完成！")