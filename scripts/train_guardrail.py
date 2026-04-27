"""
Guardrail 模型 Fine-tuning 脚本
基座模型：hfl/chinese-roberta-wwm-ext（中文 RoBERTa，110M 参数）
任务：二分类（SAFE=0 / UNSAFE=1）

==== Google Colab 使用方法 ====
1. 新建 Colab Notebook，选 T4 GPU（免费）
2. 第一格运行：
   !pip install transformers datasets scikit-learn

3. 上传 data/ 文件夹，或直接粘贴本脚本内容运行

4. 训练完成后上传到 HuggingFace Hub：
   model.push_to_hub("your-hf-username/fintech-guardrail")
   tokenizer.push_to_hub("your-hf-username/fintech-guardrail")
================================
"""

# ==== 依赖（Colab 已预装，本地需安装）====
# pip install transformers datasets scikit-learn torch accelerate

import json
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, f1_score

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

# ── 配置 ────────────────────────────────────────────────────────

BASE_MODEL   = "hfl/chinese-roberta-wwm-ext"
TRAIN_FILE   = "data/guardrail_train.jsonl"
EVAL_FILE    = "data/guardrail_eval.jsonl"
OUTPUT_DIR   = "output/guardrail_model"
MAX_LENGTH   = 128
BATCH_SIZE   = 32
EPOCHS       = 5
LR           = 2e-5
HF_REPO_NAME = "your-hf-username/fintech-guardrail"   # ← 改成你的 HuggingFace 用户名

LABEL2ID = {"SAFE": 0, "UNSAFE": 1}
ID2LABEL = {0: "SAFE",   1: "UNSAFE"}


# ── 数据集 ─────────────────────────────────────────────────────

class GuardrailDataset(Dataset):
    def __init__(self, file_path: str, tokenizer, max_length: int = MAX_LENGTH):
        self.samples = []
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                item = json.loads(line.strip())
                self.samples.append({
                    "text":  item["text"],
                    "label": int(item["label"]),
                })
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        encoding = self.tokenizer(
            item["text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels":         torch.tensor(item["label"], dtype=torch.long),
        }


# ── 评估函数 ────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    f1 = f1_score(labels, preds, average="binary")
    acc = (preds == labels).mean()

    # 详细报告（训练日志可见）
    print("\n" + classification_report(
        labels, preds,
        target_names=["SAFE", "UNSAFE"],
    ))

    return {"accuracy": acc, "f1": f1}


# ── 主训练流程 ──────────────────────────────────────────────────

def main():
    print(f"加载基座模型：{BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_dataset = GuardrailDataset(TRAIN_FILE, tokenizer)
    eval_dataset  = GuardrailDataset(EVAL_FILE,  tokenizer)

    print(f"训练集：{len(train_dataset)} 条 | 验证集：{len(eval_dataset)} 条")

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        warmup_ratio=0.1,

        # 评估 & 保存策略
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,

        # 日志
        logging_steps=20,
        report_to="none",       # Colab 不需要 wandb

        # 混合精度（T4 GPU 支持 fp16）
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("开始训练...")
    trainer.train()

    # 保存最优模型
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\n✅ 模型已保存到 {OUTPUT_DIR}")

    # 评估最终效果
    print("\n最终评估结果：")
    results = trainer.evaluate()
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")

    # 上传到 HuggingFace Hub
    print(f"\n上传到 HuggingFace Hub: {HF_REPO_NAME}")
    print("（需先运行 `huggingface-cli login`）")
    model.push_to_hub(HF_REPO_NAME)
    tokenizer.push_to_hub(HF_REPO_NAME)
    print("✅ 上传完成")


if __name__ == "__main__":
    main()
