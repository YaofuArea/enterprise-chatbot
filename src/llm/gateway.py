"""
LiteLLM Gateway — 统一 LLM 调用入口

职责：
  1. 所有 LLM 调用走这里
  2. 自动 Langfuse trace（via LiteLLM callback）
  3. Circuit Breaker：连续失败 5 次熔断 30 秒
  4. 统一 Retry：限流/连接错误自动指数退避重试
  5. Fallback：熔断时切 claude-haiku-4-5
"""

import os
import logging
from typing import Any

import litellm
import pybreaker
from litellm import completion

from src.config import settings

logger = logging.getLogger(__name__)

# ── 初始化：把 Langfuse 注册为自动回调 ──────────────────────────

def _init_gateway():
    # LiteLLM 通过环境变量识别 Langfuse
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_HOST",       settings.langfuse_host)
    os.environ.setdefault("ANTHROPIC_API_KEY",   settings.anthropic_api_key)

    if settings.langfuse_secret_key and settings.langfuse_secret_key != "your_langfuse_secret_key":
        # 每次 LLM 调用成功/失败都自动发给 Langfuse
        litellm.success_callback = ["langfuse"]
        litellm.failure_callback = ["langfuse"]
        logger.info("LiteLLM → Langfuse callbacks registered")
    else:
        logger.warning("Langfuse not configured, LiteLLM tracing disabled")

    # 启用详细 token 用量统计
    litellm.drop_params = True          # 忽略各模型不支持的参数，不报错
    litellm.set_verbose = False

_init_gateway()


# ── 主调用函数 ────────────────────────────────────────────────────

def chat(
    messages: list[dict],
    model: str | None = None,
    max_tokens: int = 2048,
    session_id: str = "",
    span_name: str = "llm_call",
    system: str | list | None = None,
    temperature: float | None = None,
    cache_system: bool = False,         # 是否对 system prompt 启用 cache_control
    **kwargs,
) -> dict[str, Any]:
    """
    统一 LLM 调用接口。

    返回标准化结果：
    {
        "content": str,
        "model": str,
        "usage": {input_tokens, output_tokens, cache_read, cache_creation},
        "cost": float,   # 美元，litellm 自动计算
    }
    """
    model = model or f"anthropic/{settings.claude_model}"

    # 构建 system 消息
    full_messages = []
    if system:
        if isinstance(system, str):
            sys_content = system
            if cache_system:
                # Anthropic cache_control 通过 extra_body 透传
                full_messages.append({
                    "role": "system",
                    "content": sys_content,
                })
            else:
                full_messages.append({"role": "system", "content": sys_content})
        else:
            # 已经是 list 格式（带 cache_control）
            full_messages.append({"role": "system", "content": system})

    full_messages.extend(messages)

    # Langfuse metadata（用于在 Langfuse 界面按 session 筛选）
    metadata = {
        "session_id": session_id,
        "span_name":  span_name,
    }

    from src.reliability.circuit_breaker import llm_breaker
    from src.reliability.retry import llm_retry

    @llm_retry
    def _call() -> dict[str, Any]:
        response = completion(
            model=model,
            messages=full_messages,
            max_tokens=max_tokens,
            metadata=metadata,
            **kwargs,
        )
        content = response.choices[0].message.content or ""
        usage   = response.usage or {}
        cost    = litellm.completion_cost(completion_response=response)
        logger.debug(
            f"[{span_name}] model={model} "
            f"in={getattr(usage, 'prompt_tokens', 0)} "
            f"out={getattr(usage, 'completion_tokens', 0)} "
            f"cost=${cost:.5f}"
        )
        return {
            "content": content,
            "model":   response.model,
            "usage": {
                "input_tokens":               getattr(usage, "prompt_tokens", 0),
                "output_tokens":              getattr(usage, "completion_tokens", 0),
                "cache_read_input_tokens":    getattr(usage, "prompt_tokens_details", {}).get("cached_tokens", 0),
                "cache_creation_input_tokens": 0,
            },
            "cost": cost,
        }

    try:
        # Circuit Breaker 包住实际调用
        return llm_breaker.call(_call)

    except pybreaker.CircuitBreakerError:
        # 熔断器 OPEN → 快速失败，切 fallback
        logger.error(f"[CircuitBreaker:llm] OPEN — falling back to haiku")
        return _fallback_chat(full_messages, max_tokens, metadata, **kwargs)

    except litellm.exceptions.RateLimitError:
        logger.warning(f"Rate limit on {model}, trying fallback...")
        return _fallback_chat(full_messages, max_tokens, metadata, **kwargs)

    except Exception as e:
        logger.error(f"LLM call failed [{span_name}]: {e}")
        raise


def _fallback_chat(messages, max_tokens, metadata, **kwargs) -> dict[str, Any]:
    """熔断或限流时的备用模型。"""
    fallback_model = "anthropic/claude-haiku-4-5"
    logger.info(f"Falling back to {fallback_model}")
    try:
        response = completion(
            model=fallback_model,
            messages=messages,
            max_tokens=max_tokens,
            metadata={**metadata, "fallback": True},
            **kwargs,
        )
        content = response.choices[0].message.content or ""
        cost    = litellm.completion_cost(completion_response=response)
        return {"content": content, "model": response.model, "usage": {}, "cost": cost}
    except Exception as e:
        logger.error(f"Fallback also failed: {e}")
        return {"content": "服务暂时不可用，请稍后重试。", "model": "fallback", "usage": {}, "cost": 0.0}
