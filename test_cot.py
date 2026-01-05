import os
import json
import re
import time
from openai import OpenAI
from tqdm import tqdm

# ================= 配置区域 =================
# vLLM 服务地址
OPENAI_API_BASE = "http://localhost:8000/v1"
OPENAI_API_KEY = "EMPTY"

# 【关键】模型名称
# 这里必须填你在 vLLM 启动命令中 --lora-modules 等号左边的名字
# 根据上一条指令，你应该填 "poetry-lora"
MODEL_NAME = "poetry-lora2"

# 输入和输出路径
INPUT_PATH = "/root/autodl-tmp/Poetry/Data/eval-data/eval_data.json"
OUTPUT_PATH = "/root/autodl-tmp/Poetry/Data/result_submit3.json"

# 初始化客户端
client = OpenAI(
    base_url=OPENAI_API_BASE,
    api_key=OPENAI_API_KEY,
)

# ================= Prompt 构建 =================


SYSTEM_PROMPT = """你是一位资深的古诗词语文教育专家，擅长给出标准的考试参考答案。
你的任务是先深度理解古诗词，然后输出符合要求的精准答案。

【解题步骤】
1. **思维链 (CoT)**：先在内心通读全诗，分析意象与情感（这部分用于辅助你理解，可以简略）。
2. **生成答案**：基于上述分析，生成符合“教科书标准”的答案。
   - **词语解释**：准确、简练，解释其在诗中的具体含义，不能包含“这里指”、“意思是”等废话。
   - **句子翻译**：以直译为主，意译为辅。要求字字落实，通顺准确，不要扩写修饰。
   - **情感选择**：精准匹配。

3. **格式输出**：最后在一个代码块中输出标准的 JSON。
请确保 JSON 格式合法，不要包含任何注释或 Markdown 标记以外的多余字符。"""


def construct_user_prompt(data):
    """根据测试数据构建 User Prompt"""
    title = data.get('title', '未知')
    author = data.get('author', '未知')
    content = data.get('content', '')

    qa_words = data.get("qa_words", [])
    qa_sents = data.get("qa_sents", [])
    choose = data.get("choose", {})

    words_str = "、".join(qa_words) if qa_words else "无"
    sents_str = "\n".join([f"- {s}" for s in qa_sents]) if qa_sents else "无"
    options_str = "\n".join([f"{k}: {v}" for k, v in choose.items()]) if choose else "无"

    few_shot_example = """
【示例任务】
【古诗信息】
标题：出塞
作者：王昌龄
内容：秦时明月汉时关，万里长征人未还。但使龙城飞将在，不教胡马度阴山。

【考核任务】
1. 请解释以下词语：但使、龙城飞将、教、胡马、度、阴山
2. 请翻译以下句子：
- 秦时明月汉时关，万里长征人未还。
- 但使龙城飞将在，不教胡马度阴山。
3. 情感选择（请选择最恰当的一项）：
A: 隐居山林的闲适与淡泊
B: 离愁别绪的哀伤与凄凉
C: 悲壮、慨叹与对和平的希望
D: 怀才不遇的愤懑与不平

【模型回答】
思维链分析：这是一首著名的边塞诗。首句互文见义，描写了跨越时空的边关冷月，暗示战争的持久；次句写征夫久戍不归的悲壮。后两句借李广喻今，表达了对良将的渴望和保卫国家、平定边患的信心。整体情感基调是悲壮而充满希望的。

```json
{
    "idx": 0,
    "ans_qa_words": {
        "但使": "只要",
        "龙城飞将": "汉朝名将李广",
        "教": "令",
        "胡马": "指侵扰内地的外族骑兵",
        "度": "越过",
        "阴山": "位于今内蒙古中部及河北北部"
    },
    "ans_qa_sents": {
        "秦时明月汉时关，万里长征人未还。": "译文依旧是秦汉时期的明月和边关，守边御敌鏖战万里征夫未回还。",
        "但使龙城飞将在，不教胡马度阴山。": "只要龙城的飞将李广如今还在，一定不会让敌人的铁蹄踏过阴山。"
    },
    "choose_id": "C"
}
```
"""

    prompt = f"""
{few_shot_example}

---
**请按照上方示例的风格和格式，完成以下新任务：**
【古诗信息】
标题：{title}
作者：{author}
内容：{content}

【考核任务】
1. 请给出以下词语的定义：{words_str}
2. 请直译以下句子：
{sents_str}
3. 情感选择（请选择最恰当的一项）：
{options_str}

【输出要求】
请先输出你的分析过程，然后在最后输出如下 JSON（仅输出 JSON，不要多余文字）：
1. **分析过程**：简要分析全诗意象、翻译大意与情感基调（这有助于你理解）。
2. **JSON 生成**：在分析后，输出一个符合下述格式的 JSON 块，词语给出定义，句子直接直译，JSON内的值必须极简，删去所有“意思是”、“描写了”等赘述。
3. **翻译准则**：以直译为主，意译为辅，不要过度修饰或扩写，确保字字落实。
```json
{{
    "idx": {data.get('idx')},
    "ans_qa_words": {{
        "词语1": "定义...",
        "词语2": "定义..."
    }},
    "ans_qa_sents": {{
        "句子1": "直译...",
        "句子2": "直译..."
    }},
    "choose_id": "A"
}}
```
"""
    return prompt



def extract_json(content, data_idx):
    """从模型回复中提取 JSON 部分，解析并进行正则清洗。"""
    
    # --- 1. 定义清洗逻辑 (新增部分) ---
    def _clean_text(text):
        if not isinstance(text, str):
            return text
        
        # 针对【词语解释】的清洗正则
        # 匹配开头是：指、是指、意思是、意为、形容、这里指、比喻、即 + 可选冒号
        text = re.sub(r"^(指|是指|意思是|意为|形容|这里指|比喻|即|是)[:：]?", "", text)
        
        # 针对【句子翻译】的清洗正则
        # 匹配开头是：翻译、译文、全句、全诗、意思是 + 可选冒号
        text = re.sub(r"^(翻译|译文|全句|全诗|意思是)[:：]?", "", text)
        
        return text.strip()

    try:
        # --- 2. 原始提取逻辑 (保持不变) ---
        # 先尝试匹配 ```json ... ``` 的代码块内 JSON
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
        if m:
            json_str = m.group(1)
        else:
            # 再尝试匹配最外层的 {...}
            m2 = re.search(r"\{(?:.|\n)*\}", content, re.DOTALL)
            if m2:
                json_str = m2.group(0)
            else:
                print(f"[警告] idx={data_idx} 未找到 JSON 格式的内容")
                return None

        json_str = json_str.strip()
        data = json.loads(json_str) # 解析成字典

        # --- 3. 执行清洗 (新增部分) ---
        # 只有解析成功了，才进去洗数据
        
        # 清洗 ans_qa_words (词语解释)
        if "ans_qa_words" in data and isinstance(data["ans_qa_words"], dict):
            for k, v in data["ans_qa_words"].items():
                data["ans_qa_words"][k] = _clean_text(v)
        
        # 清洗 ans_qa_sents (句子翻译)
        if "ans_qa_sents" in data and isinstance(data["ans_qa_sents"], dict):
            for k, v in data["ans_qa_sents"].items():
                data["ans_qa_sents"][k] = _clean_text(v)

        return data

    except json.JSONDecodeError as e:
        print(f"[错误] idx={data_idx} JSON 解析失败: {e}")
        return None


def get_response(data):
    """调用 vLLM（通过 OpenAI 兼容接口）进行推理并提取 JSON 结果。"""
    prompt = construct_user_prompt(data)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                top_p=0.9,
                max_tokens=2048,
                stop=None
            )

            # 获取内容（兼容回复结构）
            content = None
            if hasattr(response, 'choices') and len(response.choices) > 0:
                # 不同版本可能返回不同结构，尽量安全访问
                choice0 = response.choices[0]
                if hasattr(choice0, 'message') and hasattr(choice0.message, 'content'):
                    content = choice0.message.content
                elif isinstance(choice0, dict) and 'message' in choice0 and 'content' in choice0['message']:
                    content = choice0['message']['content']

            if content is None:
                # 兜底尝试直接读取 text
                content = getattr(response, 'content', '')

            result = extract_json(content, data.get('idx'))
            if result:
                result['idx'] = data.get('idx')
                if 'choose_id' in result and isinstance(result['choose_id'], str):
                    result['choose_id'] = result['choose_id'].strip().upper().replace('.', '')
                return result

        except Exception as e:
            print(f"[异常] idx={data.get('idx')} 第 {attempt+1} 次尝试失败: {e}")
            time.sleep(1)

    # 三次都失败，返回兜底空结果
    print(f"[失败] idx={data.get('idx')} 放弃，使用默认空值")
    return {
        "idx": data.get("idx"),
        "ans_qa_words": {w: "未生成" for w in data.get("qa_words", [])},
        "ans_qa_sents": {s: "未生成" for s in data.get("qa_sents", [])},
        "choose_id": "C"
    }


# ================= 主程序 =================
def main():
    if not os.path.exists(INPUT_PATH):
        print(f"❌ 找不到输入文件: {INPUT_PATH}")
        return

    print(f"🚀 开始加载数据: {INPUT_PATH}")
    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        input_data = json.load(f)

    # 调试模式：只跑前 5 条看看效果（如需开启请解注释）
    # input_data = input_data[:5]

    output_data = []
    print(f"🔄 正在推理 {len(input_data)} 条数据，模型: {MODEL_NAME}...")

    for data in tqdm(input_data, desc="Processing"):
        res = get_response(data)
        output_data.append(res)

        # 实时保存（防止中途断电）
        if len(output_data) % 10 == 0:
            with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=4)

    # 最终保存
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)

    print(f"\n✅ 全部完成！结果已保存至: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()


# 使用说明：在确认 vLLM 服务已经按兼容 OpenAI API 的方式启动后运行本脚本。
# 例如：
# python Poetry/test_cot.py


