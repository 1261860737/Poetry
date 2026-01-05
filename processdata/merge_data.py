import os
import json
from tqdm import tqdm

# 1. 定义你的原始数据根目录 (根据你的截图路径)
source_root = "/root/autodl-tmp/Poetry/Data/train-data"

# 2. 定义目标输出文件 (直接输出到 LLaMA-Factory 的 data 目录下)
output_file = "/root/autodl-tmp/Poetry/LLaMA-Factory/data/poetry_all.json"

merged_data = []
file_count = 0

print(f"正在扫描目录: {source_root} ...")

# 3. 递归遍历所有子文件夹
for root, dirs, files in os.walk(source_root):
    for file in files:
        if file.endswith(".json"): # 只要是 json 文件都读进来
            file_path = os.path.join(root, file)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 确保是列表格式
                    if isinstance(data, list):
                        merged_data.extend(data)
                        file_count += 1
                        print(f"  [+] 已合并: {file_path} (当前总数: {len(merged_data)})")
                    else:
                        print(f"  [!] 跳过非列表格式文件: {file_path}")
            except Exception as e:
                print(f"  [x] 读取错误 {file_path}: {e}")

# 4. 保存合并后的大文件
print(f"\n正在保存合并数据到: {output_file} ...")
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(merged_data, f, ensure_ascii=False, indent=2)

print(f"\n✅ 成功！共合并了 {file_count} 个文件，总计 {len(merged_data)} 条数据。")