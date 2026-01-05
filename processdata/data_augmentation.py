import os
import json
import random
from tqdm import tqdm

# ================= 配置区域 =================
# 原始数据根目录
SOURCE_ROOT = "/root/autodl-tmp/Poetry/Data/train-data" 
# 输出文件路径
OUTPUT_FILE = "/root/autodl-tmp/Poetry/LLaMA-Factory/data/poetry_train_01.json"
SEED = 42

# ================= 核心逻辑 =================

def format_cot_output(item):
    """
    构建长任务的 Output：包含思维链 + 最终标准 JSON
    """
    title = item.get("title", "未知标题")
    keywords = item.get("keywords", {})
    translation = item.get("trans", "暂无翻译")
    emotion = item.get("emotion", "未标注")
    
    # 1. 格式化关键词 (用于思维链阅读)
    keywords_str = "\n".join([f"   - **{k}**：{v}" for k, v in keywords.items()])
    
    # 2. 构造最终 JSON (关键修改：这里要完全对齐比赛的提交格式！)
    # 比赛要求 keys: ans_qa_words, ans_qa_sents, choose_id
    # 我们把全文翻译放入 ans_qa_sents，把情感放入 choose_id
    final_json = {
        "idx": item.get("idx", 0),
        "ans_qa_words": keywords,
        "ans_qa_sents": {
            "全文翻译": translation 
        },
        "choose_id": emotion 
    }
    final_json_str = json.dumps(final_json, ensure_ascii=False, indent=4)

    # 3. 构建思维链 (Chain of Thought)
    thinking_process = f"""作为古诗词鉴赏专家，我将从词义、译文、情感三个维度对《{title}》进行深度解析：

1. **词语与典故解构**：
   首先理解诗中关键意象与生僻词：
{keywords_str}

2. **全词白话意译**：
   在理解词义的基础上，还原整首诗的意境：
   > {translation}

3. **情感与主旨研判**：
   综合全词意象，本词的核心情感基调为：**{emotion}**。

4. **最终标准输出**：
```json
{final_json_str}
```"""
    return thinking_process

def generate_mixed_dataset():
    mixed_data = []
    stats = {"long": 0, "short_word": 0, "short_trans": 0, "short_emo": 0}
    
    print(f"🚀 开始遍历目录: {SOURCE_ROOT} ...")
    
    # 遍历所有文件
    for root, dirs, files in os.walk(SOURCE_ROOT):
        for file in files:
            if not file.endswith(".json"):
                continue
                
            file_path = os.path.join(root, file)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    raw_data = json.load(f)
                    # 兼容处理：无论是一个 dict 还是 list[dict]
                    if isinstance(raw_data, dict):
                        raw_data = [raw_data]
                    
                    for item in raw_data:
                        # 略过坏数据
                        if "content" not in item: continue
                        
                        title = item.get('title', '无题')
                        content = item.get('content', '')
                        keywords = item.get("keywords", {})
                        trans = item.get("trans", "")
                        emotion = item.get("emotion", "")

                        # --- 任务 1: 长任务 (CoT + JSON) ---
                        # 这里的 Instruction 稍微复杂一点，触发 CoT
                        mixed_data.append({
                            "instruction": "请对给定的古诗词进行深度赏析。要求先解释关键生僻词与典故，然后提供全文翻译，最后总结情感主旨，并以 JSON 格式输出。",
                            "input": f"【标题】{title}\n【内容】{content}",
                            "output": format_cot_output(item)
                        })
                        stats["long"] += 1

                        # --- 任务 2: 短任务 - 词语解释 (提升 BLEU_Words) ---
                        for word, meaning in keywords.items():
                            mixed_data.append({
                                "instruction": f"请解释古诗《{title}》中的词语：“{word}”。",
                                "input": f"原诗：{content}",
                                "output": meaning 
                            })
                            stats["short_word"] += 1

                        # --- 任务 3: 短任务 - 全文翻译 (提升 BLEU_Sents) ---
                        if trans:
                            mixed_data.append({
                                "instruction": f"请将古诗《{title}》翻译成现代汉语。",
                                "input": f"原诗：{content}",
                                "output": trans
                            })
                            stats["short_trans"] += 1

                        # --- 任务 4: 短任务 - 情感 (提升 Task A) ---
                        if emotion:
                            mixed_data.append({
                                "instruction": f"古诗《{title}》的情感基调是什么？",
                                "input": f"原诗：{content}",
                                "output": emotion
                            })
                            stats["short_emo"] += 1

            except Exception as e:
                print(f"⚠️ 读取出错 {file_path}: {e}")

    # 打乱数据
    random.seed(SEED)
    random.shuffle(mixed_data)

    # 保存
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(mixed_data, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 处理完成！")
    print(f"📊 数据统计：")
    print(f"   - 长任务 (CoT) : {stats['long']}")
    print(f"   - 短任务 (词义): {stats['short_word']}")
    print(f"   - 短任务 (翻译): {stats['short_trans']}")
    print(f"   - 短任务 (情感): {stats['short_emo']}")
    print(f"📈 总样本数: {len(mixed_data)}")
    print(f"💾 文件已保存至: {OUTPUT_FILE}")

if __name__ == "__main__":
    generate_mixed_dataset()