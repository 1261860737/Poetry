import os
import json
import re
import time
import ast
from openai import OpenAI
from tqdm import tqdm

# ================= 配置区域 =================
OPENAI_API_BASE = "http://localhost:8000/v1"
OPENAI_API_KEY = "EMPTY"

MODEL_NAME = "poetry-lora"

INPUT_PATH = "/root/autodl-tmp/Poetry/Data/eval-data/eval_data.json"
OUTPUT_PATH = "/root/autodl-tmp/Poetry/Data/result_submit6.json"

client = OpenAI(base_url=OPENAI_API_BASE, api_key=OPENAI_API_KEY)

# ================= 1. System Prompt (内松外紧策略) =================
SYSTEM_PROMPT = """你是一位精准的古诗词数据提取专家。
你的任务是先在 <Analysis> 标签中简要分析意象与情感（确保理解准确），然后输出最干练、符合字典标准的 JSON。

【JSON 字段约束】
1. ans_qa_words: 仅输出核心词义，严禁出现"指"、"意思是"、"代指"等引导词。
2. ans_qa_sents: 严格直译，字字落实，严禁扩写或增加感情色彩。
3. 必须输出合法 JSON，禁止任何额外说明。"""

# ================= 2. User Prompt (去 CoT 化范例) =================
def construct_user_prompt(data):
    title = data.get('title', '未知')
    content = data.get('content', '')
    qa_words = data.get("qa_words", [])
    qa_sents = data.get("qa_sents", [])
    choose = data.get("choose", {})

    words_str = "、".join(qa_words) if qa_words else "无"
    sents_str = "\n".join([f"- {s}" for s in qa_sents]) if qa_sents else "无"
    options_str = "\n".join([f"{k}: {v}" for k, v in choose.items()]) if choose else "无"

    # 修改：Few-shot 改为极简风格，诱导 12.25 模型放弃啰嗦
    few_shot_example = """
【示例】
输入：解释“但使”，翻译“秦时明月汉时关”。
回复：
<Analysis>这是一首边塞诗，表达了对良将的渴望。</Analysis>
```json
{
    "idx": 0,
    "ans_qa_words": { "但使": "只要" },
    "ans_qa_sents": { "秦时明月汉时关": "依旧是秦汉时期的明月和边关" },
    "choose_id": "C"
}
```"""

    prompt = f"""{few_shot_example}
【新任务】针对《{title}》直接输出JSON。 原诗：{content} 词语：{words_str} 句子： {sents_str} 选项： {options_str}

要求：先写 <Analysis>，再写 JSON。JSON 内容必须极简。

JSON

{{
    "idx": {data.get('idx', 0)},
    "ans_qa_words": {{...}},
    "ans_qa_sents": {{...}},
    "choose_id": ""
}}
"""
    return prompt

# ================= 3. 增强版清洗与提取函数 =================
def extract_json(content, data_idx):
    def _deep_clean(text):
        if not isinstance(text, str):
            return text
        # 1. 剔除常见的解释性前缀 (BLEU 提分核心)
        noise_pattern = r"^(指|是指|意思是|意为|形容|这里指|比喻|即|是|翻译|译文|全句|全诗)[:：]?"
        text = re.sub(noise_pattern, "", text)
        # 2. 剔除括号内容
        text = re.sub(r"（.*?）", "", text)
        # 3. 去除末尾多余标点
        text = text.rstrip("。，.！ ")
        return text.strip()

    try:
        # 提取 JSON 块
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
        if m:
            json_str = m.group(1)
        else:
            m2 = re.search(r"\{(?:.|\n)*\}", content, re.DOTALL)
            json_str = m2.group(0) if m2 else ""

        if not json_str:
            return None

        # 使用 ast 兼容非法控制字符 (解决 idx=92 问题)
        try:
            data = json.loads(json_str)
        except Exception:
            eval_str = json_str.replace("null", "None").replace("true", "True").replace("false", "False")
            data = ast.literal_eval(eval_str)

        # 暴力清洗 value
        if data:
            if "ans_qa_words" in data and isinstance(data["ans_qa_words"], dict):
                data["ans_qa_words"] = {k: _deep_clean(v) for k, v in data["ans_qa_words"].items()}
            if "ans_qa_sents" in data and isinstance(data["ans_qa_sents"], dict):
                data["ans_qa_sents"] = {k: _deep_clean(v) for k, v in data["ans_qa_sents"].items()}
        return data
    except Exception:
        return None


def align_result(data, res):
    """确保返回结果包含所有期望的 keys 并做简单对齐匹配。"""
    def _norm(s):
        if not isinstance(s, str):
            return s
        # 去空白和常见标点，便于匹配
        return re.sub(r"[\s\p{P}\p{S}]", "", s)

    qa_words = data.get('qa_words', []) or []
    qa_sents = data.get('qa_sents', []) or []

    src_words = res.get('ans_qa_words') if isinstance(res.get('ans_qa_words'), dict) else {}
    src_sents = res.get('ans_qa_sents') if isinstance(res.get('ans_qa_sents'), dict) else {}

    # 对词语进行对齐：优先精确匹配，其次模糊包含匹配，最后兜底 "未生成"
    aligned_words = {}
    for w in qa_words:
        if w in src_words and src_words[w]:
            aligned_words[w] = src_words[w]
            continue
        found = None
        for k, v in src_words.items():
            try:
                if k and (w in k or k in w or _norm(k) == _norm(w)):
                    found = v
                    break
            except Exception:
                continue
        aligned_words[w] = found if found else "未生成"

    # 对句子进行对齐：使用规范化后匹配
    aligned_sents = {}
    for s in qa_sents:
        if s in src_sents and src_sents[s]:
            aligned_sents[s] = src_sents[s]
            continue
        found = None
        ns = _norm(s)
        for k, v in src_sents.items():
            try:
                if not isinstance(k, str):
                    continue
                if ns and (ns in _norm(k) or _norm(k) in ns or _norm(k) == ns):
                    found = v
                    break
            except Exception:
                continue
        aligned_sents[s] = found if found else "未生成"

    res['ans_qa_words'] = aligned_words
    res['ans_qa_sents'] = aligned_sents

    # 标准化选择项
    if 'choose_id' in res and isinstance(res['choose_id'], str):
        res['choose_id'] = res['choose_id'].strip().upper().replace('.', '')
        if res['choose_id'] == '':
            res['choose_id'] = 'C'
    else:
        res['choose_id'] = res.get('choose_id', 'C') or 'C'

    return res

def get_response(data):
    prompt = construct_user_prompt(data)
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                top_p=0.9,
                max_tokens=2048
            )
            # 兼容不同 SDK 返回结构
            content = ""
            if hasattr(response, "choices"):
                choice = response.choices[0]
                if hasattr(choice, "message"):
                    content = choice.message.content
                elif isinstance(choice, dict) and "message" in choice:
                    content = choice["message"].get("content", "")
                else:
                    content = getattr(choice, "text", "")
            else:
                content = str(response)

            res_json = extract_json(content, data.get('idx'))
            if res_json:
                res_json['idx'] = data.get('idx')
                try:
                    return align_result(data, res_json)
                except Exception:
                    return res_json
        except Exception:
            time.sleep(1)
            continue

    # 三次尝试后返回兜底结果（确保包含所需键并对齐为空占位）
    fallback = {
        "idx": data.get("idx"),
        "choose_id": "C",
        "ans_qa_words": {w: "未生成" for w in (data.get('qa_words') or [])},
        "ans_qa_sents": {s: "未生成" for s in (data.get('qa_sents') or [])}
    }
    return fallback

def main():
    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    results = []
    for data in tqdm(input_data):
        results.append(get_response(data))
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"✅ 完成！保存在 {OUTPUT_PATH}")

if __name__ == "__main__":
    main()