#!/bin/bash

set -e

# 1. 下载 SQuAD 数据集
echo "==> Downloading SQuAD dataset..."
wget https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json
wget https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json

# 2. 创建模型目录
mkdir -p /mnt/squad/bert-base-uncased
cd /mnt/squad/bert-base-uncased

# 3. 直接下载 BERT 模型文件
echo "==> Downloading BERT model files..."

# 配置文件
wget https://huggingface.co/bert-base-uncased/resolve/main/config.json

# 模型权重 (440MB)
wget https://huggingface.co/bert-base-uncased/resolve/main/pytorch_model.bin

# 分词器文件
wget https://huggingface.co/bert-base-uncased/resolve/main/vocab.txt
wget https://huggingface.co/bert-base-uncased/resolve/main/tokenizer.json
wget https://huggingface.co/bert-base-uncased/resolve/main/tokenizer_config.json

# 可选文件
wget https://huggingface.co/bert-base-uncased/resolve/main/special_tokens_map.json || true

echo "==> Verifying downloads..."
ls -lh /mnt/squad/bert-base-uncased/

echo "==> ✓ All files downloaded!"
echo ""
echo "Downloaded files:"
echo "  - /mnt/squad/train-v1.1.json"
echo "  - /mnt/squad/dev-v1.1.json"
echo "  - /mnt/squad/bert-base-uncased/"