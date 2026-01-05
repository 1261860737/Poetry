from modelscope import snapshot_download

# 下载 Unsloth 优化版的 14B-4bit 模型
model_dir = snapshot_download(
    'unsloth/Qwen2.5-14B-Instruct-bnb-4bit', 
    cache_dir='/root/autodl-tmp/models'  # <--- 请确保这里是你那块大硬盘的路径
)
print(f"训练模型已下载至: {model_dir}")

# (可选) 如果你想对比，也可以下载原版 14B (注意 4090 跑原版推理需自行量化或用 vllm 自动量化)
# snapshot_download('qwen/Qwen2.5-14B-Instruct', cache_dir='/root/autodl-tmp/models')