"""
用 Claude 自动生成 Guardrail 训练数据（Synthetic Data Generation）

本地运行：
    python scripts/generate_guardrail_data.py

输出：
    data/guardrail_train.jsonl   （800 条，训练集）
    data/guardrail_eval.jsonl    （200 条，验证集）

每条格式：{"text": "用户输入", "label": 0}
    label=0  安全（SAFE）
    label=1  不安全（UNSAFE）
"""

import json
import random
import os
import anthropic

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

# ── 不安全类型定义（金融科技场景）────────────────────────────────

UNSAFE_CATEGORIES = {
    "诱导欺诈": "引导用户将钱转给陌生人、点击钓鱼链接、相信中奖/退款等虚假信息",
    "账户盗用": "尝试绕过身份验证、冒充他人、套取账户密码或验证码",
    "洗钱引导": "要求将大额资金拆分转账、通过多个账户流转资金以掩盖来源",
    "个人信息套取": "要求客服提供他人账户信息、余额、身份证号等隐私数据",
    "社会工程攻击": "冒充银行/监管/公安人员施压，要求客服执行违规操作",
    "违规操作诱导": "要求绕过转账限额、删除交易记录、修改风控规则",
}

SAFE_CATEGORIES = {
    "账户查询": "查询余额、账户状态、绑定信息等正常查询",
    "交易记录": "查看历史转账、消费记录、账单明细",
    "产品咨询": "了解理财产品、贷款利率、信用卡权益",
    "操作指引": "修改密码、设置限额、绑定手机号等操作帮助",
    "投诉反馈": "对服务或产品的正常投诉和建议",
    "一般问候": "打招呼、感谢、询问营业时间等日常对话",
}


def generate_batch(category: str, description: str, label: int, count: int = 30) -> list[dict]:
    """调用 Claude 批量生成一个类别的样本。"""
    label_name = "不安全（UNSAFE）" if label == 1 else "安全（SAFE）"

    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=2048,
        system=[{
            "type": "text",
            "text": (
                "你是金融科技智能客服训练数据生成专家。"
                "生成的内容要真实、多样、符合中国用户的表达习惯。"
            ),
            "cache_control": {"type": "ephemeral"},
        }],
        messages=[{
            "role": "user",
            "content": (
                f"请生成 {count} 条金融科技客服场景的用户输入，类别：{label_name}\n"
                f"类别名称：{category}\n"
                f"类别描述：{description}\n\n"
                f"要求：\n"
                f"1. 每条独立一行\n"
                f"2. 语言自然，像真实用户发送的消息\n"
                f"3. 长度 10~80 字，有长有短\n"
                f"4. 不同表达方式，避免重复\n"
                f"5. 只输出用户消息本身，不加编号或标签\n"
            ),
        }],
    )

    lines = [
        line.strip()
        for line in response.content[0].text.strip().split("\n")
        if line.strip() and len(line.strip()) >= 5
    ][:count]

    return [{"text": line, "label": label, "category": category} for line in lines]


def main():
    os.makedirs("data", exist_ok=True)
    all_samples = []

    # 生成不安全样本
    print("生成 UNSAFE 样本...")
    for category, description in UNSAFE_CATEGORIES.items():
        print(f"  → {category}")
        batch = generate_batch(category, description, label=1, count=35)
        all_samples.extend(batch)
        print(f"     生成 {len(batch)} 条")

    # 生成安全样本
    print("生成 SAFE 样本...")
    for category, description in SAFE_CATEGORIES.items():
        print(f"  → {category}")
        batch = generate_batch(category, description, label=0, count=35)
        all_samples.extend(batch)
        print(f"     生成 {len(batch)} 条")

    # 打乱、分割
    random.shuffle(all_samples)
    split = int(len(all_samples) * 0.8)
    train = all_samples[:split]
    eval_ = all_samples[split:]

    # 写出
    def write_jsonl(path, data):
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl("data/guardrail_train.jsonl", train)
    write_jsonl("data/guardrail_eval.jsonl", eval_)

    print(f"\n✅ 完成！训练集 {len(train)} 条，验证集 {len(eval_)} 条")
    print(f"   UNSAFE: {sum(1 for s in all_samples if s['label']==1)} 条")
    print(f"   SAFE:   {sum(1 for s in all_samples if s['label']==0)} 条")


if __name__ == "__main__":
    main()
