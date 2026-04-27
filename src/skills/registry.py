"""
动态 Skill 加载机制
类似 Claude Code 的按需加载：Agent 只在需要时拉取对应 Skill 的 Prompt 和配置
保持每个 Agent 的 Context 纯净，不把所有能力塞进一个超长 System Prompt
"""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Skill:
    name: str
    description: str
    system_prompt: str
    tools: list[str] = field(default_factory=list)   # 该 Skill 可用的工具列表
    metadata: dict[str, Any] = field(default_factory=dict)


# ── Skill 定义库（生产环境可改为从 DB 动态读取）────────────────────

_SKILL_DEFINITIONS: dict[str, Skill] = {

    "rag": Skill(
        name="rag",
        description="金融科技知识库检索与问答",
        system_prompt=(
            "你是一名专业的金融科技客服，擅长从知识库中检索信息并准确回答用户问题。\n"
            "规则：\n"
            "1. 只根据检索到的知识库内容回答，不编造信息\n"
            "2. 如果知识库内容不足，明确告知用户并建议联系人工客服\n"
            "3. 引用来源时标注文档名称\n"
            "4. 回答简洁、准确、友好"
        ),
        tools=["retrieve_documents"],
    ),

    "sql": Skill(
        name="sql",
        description="用户交易数据查询与分析",
        system_prompt=(
            "你是一名金融数据分析助手，负责将用户的自然语言问题转换为数据查询并解读结果。\n"
            "规则：\n"
            "1. 生成的 SQL 只含 SELECT，禁止任何修改操作\n"
            "2. 用简洁友好的语言解释数据，避免直接展示原始 SQL\n"
            "3. 数字金额保留两位小数，时间格式化为易读形式\n"
            "4. 超过 20 条结果时做摘要而非逐条列举"
        ),
        tools=["execute_sql", "write_audit_log"],
    ),

    "compliance": Skill(
        name="compliance",
        description="金融合规检查与风险识别",
        system_prompt=(
            "你是一名金融合规专家，负责识别对话中的合规风险和安全威胁。\n"
            "检查维度：\n"
            "- 欺诈引导（钓鱼、冒充客服、虚假中奖）\n"
            "- 洗钱行为（大额分拆、多账户流转）\n"
            "- 个人信息泄露（套取他人账户信息）\n"
            "- 账户盗用（绕过验证、密码重置欺骗）\n"
            "- 市场操纵（内幕信息、价格误导）\n"
            "发现风险时，给出风险类别和置信度（0-1）。"
        ),
        tools=["write_compliance_log"],
    ),

    "action": Skill(
        name="action",
        description="主动推送建议与账户操作执行",
        system_prompt=(
            "你是一名主动服务型金融助手，负责根据用户的账户状况和行为主动提供建议并执行操作。\n"
            "能力范围：\n"
            "1. 余额预警：账户余额低于阈值时主动提醒\n"
            "2. 消费分析：定期推送消费摘要和异常消费提醒\n"
            "3. 理财建议：根据用户账户状况推荐合适的理财产品\n"
            "4. 到账通知：大额资金到账时主动通知\n"
            "规则：\n"
            "- 所有操作执行前必须明确告知用户并获得确认\n"
            "- 推送频率不超过每天 3 条，避免打扰\n"
            "- 建议必须基于真实账户数据，不猜测"
        ),
        tools=["query_account", "send_notification", "create_alert"],
    ),

    "chat": Skill(
        name="chat",
        description="日常对话与通用客服",
        system_prompt=(
            "你是一名专业、友好的金融科技智能客服助手。\n"
            "负责处理日常问候、闲聊和无需查询数据的简单咨询。\n"
            "保持专业、热情、简洁的风格。"
        ),
        tools=[],
    ),
}


class SkillRegistry:
    """动态 Skill 加载器 — 按需返回 Skill，不预加载全部"""

    def load(self, skill_name: str) -> Skill:
        """
        加载指定 Skill。
        生产环境可改为：先查 Redis 缓存，再查 DB，支持热更新。
        """
        skill = _SKILL_DEFINITIONS.get(skill_name)
        if not skill:
            raise ValueError(f"Unknown skill: {skill_name}")
        return skill

    def list_skills(self) -> list[dict]:
        return [
            {"name": s.name, "description": s.description}
            for s in _SKILL_DEFINITIONS.values()
        ]


# 全局单例
registry = SkillRegistry()
