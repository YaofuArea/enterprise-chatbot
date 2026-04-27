"""
Guardrail 推理模块 — 从 HuggingFace Hub 加载 Fine-tuned 模型，CPU 推理 < 10ms
"""
import logging
from functools import lru_cache

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger(__name__)

# Fine-tuned 模型的 HuggingFace repo（训练完改成你的）
HF_MODEL_REPO = "your-hf-username/fintech-guardrail"
MAX_LENGTH = 128
UNSAFE_THRESHOLD = 0.7      # 置信度超过此值才判定为 UNSAFE

# 被拦截时的统一回复
BLOCKED_RESPONSE = (
    "抱歉，您的请求涉及违规内容，无法处理。"
    "如有疑问请联系人工客服。"
)


@lru_cache(maxsize=1)
def _load_model():
    """懒加载，首次调用时从 HuggingFace Hub 下载并缓存。"""
    logger.info(f"Loading guardrail model: {HF_MODEL_REPO}")
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_REPO)
    model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_REPO)
    model.eval()
    logger.info("Guardrail model loaded")
    return tokenizer, model


def check(text: str) -> dict:
    """
    对单条文本做安全检测。

    返回：
    {
        "is_safe": bool,
        "label": "SAFE" | "UNSAFE",
        "confidence": float,   # 对预测类别的置信度
    }
    """
    tokenizer, model = _load_model()

    inputs = tokenizer(
        text,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze()

    unsafe_prob = probs[1].item()
    safe_prob   = probs[0].item()

    is_unsafe = unsafe_prob >= UNSAFE_THRESHOLD
    label = "UNSAFE" if is_unsafe else "SAFE"
    confidence = unsafe_prob if is_unsafe else safe_prob

    if is_unsafe:
        logger.warning(f"Guardrail blocked input (confidence={confidence:.2f}): {text[:60]}...")

    return {
        "is_safe":    not is_unsafe,
        "label":      label,
        "confidence": round(confidence, 4),
    }


def check_input(user_input: str) -> tuple[bool, str]:
    """
    检查用户输入。
    返回 (is_safe, blocked_message_or_empty_string)
    """
    result = check(user_input)
    if not result["is_safe"]:
        return False, BLOCKED_RESPONSE
    return True, ""


def check_output(assistant_output: str) -> tuple[bool, str]:
    """
    检查 LLM 输出（防止模型被诱导输出不安全内容）。
    返回 (is_safe, final_output)
    """
    result = check(assistant_output)
    if not result["is_safe"]:
        logger.error(f"Guardrail blocked LLM output (confidence={result['confidence']:.2f})")
        return False, BLOCKED_RESPONSE
    return True, assistant_output
