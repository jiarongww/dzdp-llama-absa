"""Prompt templates for ABSA and summarization tasks."""

from typing import Dict, List, Optional
import json


# ABSA Task Prompts
ABSA_INSTRUCTION = """从以下评论中抽取属性并判断其情感，输出 JSON 格式。

属性类别：菜品、服务、环境、价格、位置、其他
情感极性：pos（正面）、neg（负面）、neu（中性）

输出格式：
{
  "attributes": [{"span": [开始位置, 结束位置], "label": "属性类别"}],
  "sentiments": [{"attribute": "属性类别", "polarity": "情感极性"}]
}"""

ABSA_SYSTEM_PROMPT = """你是一个专业的中文餐厅评论分析助手。你需要准确识别评论中提到的餐厅属性并判断对应的情感倾向。

注意事项：
1. 仔细阅读评论，识别所有相关属性
2. 准确定位属性在文本中的位置
3. 客观判断情感倾向，避免主观偏见
4. 如果某个属性没有明确情感倾向，标记为中性
5. 输出格式必须是有效的 JSON"""

def create_absa_prompt(text: str, few_shot: bool = False) -> str:
    """Create ABSA prompt for given text."""
    if few_shot:
        return create_few_shot_absa_prompt(text)
    
    return f"""{ABSA_INSTRUCTION}

评论：{text}

输出："""


def create_few_shot_absa_prompt(text: str) -> str:
    """Create few-shot ABSA prompt with examples."""
    examples = [
        {
            "input": "这家店的菜品很不错，味道很棒，但是服务态度一般，环境有点吵",
            "output": {
                "attributes": [
                    {"span": [4, 6], "label": "菜品"},
                    {"span": [14, 16], "label": "服务"},
                    {"span": [22, 24], "label": "环境"}
                ],
                "sentiments": [
                    {"attribute": "菜品", "polarity": "pos"},
                    {"attribute": "服务", "polarity": "neu"},
                    {"attribute": "环境", "polarity": "neg"}
                ]
            }
        }
    ]
    
    prompt = f"{ABSA_INSTRUCTION}\n\n"
    
    for i, example in enumerate(examples, 1):
        prompt += f"示例{i}：\n"
        prompt += f"评论：{example['input']}\n"
        prompt += f"输出：{json.dumps(example['output'], ensure_ascii=False, separators=(',', ':'))}\n\n"
    
    prompt += f"现在分析以下评论：\n评论：{text}\n\n输出："
    return prompt


# Summarization Prompts
SUMMARY_INSTRUCTION = """请基于属性维度为该餐厅生成简洁的摘要，要求如下：

1. 覆盖主要属性：菜品、环境、服务、价格、位置（如有相关评论）
2. 保持客观，避免夸张表述
3. 每句话不超过30字
4. 总长度控制在3-5句话
5. 避免重复信息"""

SUMMARY_SYSTEM_PROMPT = """你是一个专业的餐厅评论摘要生成助手。你需要根据多条评论生成准确、简洁、有用的餐厅摘要。

摘要原则：
1. 客观性：基于事实，避免主观判断
2. 全面性：涵盖用户关心的主要属性
3. 简洁性：语言精练，信息密度高
4. 实用性：对潜在顾客有参考价值
5. 一致性：保持语言风格统一"""


def create_summary_prompt(restaurant_id: str, reviews: List[str], 
                         attributes_focus: Optional[List[str]] = None) -> str:
    """Create summarization prompt for restaurant reviews."""
    
    focus_attrs = attributes_focus or ["菜品", "环境", "服务", "价格", "位置"]
    focus_text = "、".join(focus_attrs)
    
    reviews_text = "\n".join([f"{i+1}. {review}" for i, review in enumerate(reviews)])
    
    return f"""{SUMMARY_INSTRUCTION}

餐厅ID：{restaurant_id}
关注属性：{focus_text}

评论内容：
{reviews_text}

请生成摘要："""


def create_aspect_summary_prompt(restaurant_id: str, aspect: str, 
                                reviews: List[str]) -> str:
    """Create aspect-specific summary prompt."""
    
    reviews_text = "\n".join([f"- {review}" for review in reviews])
    
    return f"""请基于以下评论，生成关于"{aspect}"方面的简洁摘要（1-2句话）：

餐厅ID：{restaurant_id}

相关评论：
{reviews_text}

{aspect}摘要："""


# Instruction formatting for training
def format_instruction_example(review_text: str, gold_attributes: List[Dict], 
                              gold_sentiments: List[Dict]) -> Dict[str, str]:
    """Format review as instruction example for training."""
    
    output_dict = {
        "attributes": gold_attributes,
        "sentiments": gold_sentiments
    }
    
    return {
        "instruction": ABSA_INSTRUCTION,
        "input": review_text,
        "output": json.dumps(output_dict, ensure_ascii=False, separators=(',', ':'))
    }


def format_alpaca_example(review_text: str, gold_attributes: List[Dict], 
                         gold_sentiments: List[Dict]) -> str:
    """Format as Alpaca-style prompt for training."""
    
    instruction_data = format_instruction_example(review_text, gold_attributes, gold_sentiments)
    
    return f"""### Instruction:
{instruction_data['instruction']}

### Input:
{instruction_data['input']}

### Response:
{instruction_data['output']}"""


# Chat template formatting
def format_chat_template(review_text: str, tokenizer_chat_template: Optional[str] = None) -> str:
    """Format prompt using chat template."""
    
    messages = [
        {"role": "system", "content": ABSA_SYSTEM_PROMPT},
        {"role": "user", "content": create_absa_prompt(review_text)}
    ]
    
    if tokenizer_chat_template:
        # Use tokenizer's chat template if available
        return tokenizer_chat_template.format(messages=messages)
    else:
        # Fallback format
        formatted = f"<|system|>\n{ABSA_SYSTEM_PROMPT}\n\n"
        formatted += f"<|user|>\n{create_absa_prompt(review_text)}\n\n"
        formatted += "<|assistant|>\n"
        return formatted


# Quality guidelines for summaries
SUMMARY_QUALITY_GUIDELINES = {
    "objectivity": "基于事实陈述，避免主观色彩浓厚的形容词",
    "completeness": "涵盖用户关心的主要属性维度",
    "conciseness": "信息密度高，无冗余表述",
    "usefulness": "对潜在消费者有实际参考价值",
    "readability": "语言自然流畅，易于理解"
}


def get_quality_prompt() -> str:
    """Get quality guidelines prompt for summary generation."""
    guidelines = []
    for key, desc in SUMMARY_QUALITY_GUIDELINES.items():
        guidelines.append(f"- {desc}")
    
    return f"""摘要质量要求：
{chr(10).join(guidelines)}"""