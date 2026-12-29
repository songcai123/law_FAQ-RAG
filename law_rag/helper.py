from openai import OpenAI
from base.config import config
from base.logger import logger

client = OpenAI(base_url=config.OPENAI_BASE_URL, api_key=config.OPENAI_API_KEY)

SYSTEM_PROMPT = "你是一名专业、严谨的法律咨询助手，能够根据用户输入的Prompt严格执行并返回可靠的结果"


# 关闭 qwen 系列深度思考（thinking tokens 会显著增加首 token 延迟与总耗时）
# DashScope 兼容模式通过 extra_body 传 enable_thinking=False
NO_THINKING = {"enable_thinking": False}


def call_llm(prompt):
    try:
        completion = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            extra_body=NO_THINKING,
        )
        content = completion.choices[0].message.content if completion.choices else None
        if not content:
            logger.error("LLM 没有返回内容")
            return "错误: LLM没有返回内容"
        return content
    except Exception as e:
        logger.error(f"LLM 调用失败: {e}")
        return f"错误: 调用LLM失败 - {e}"


def call_llm_stream(prompt):
    """流式调用 LLM，逐段 yield 增量文本"""
    stream = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        stream=True,
        extra_body=NO_THINKING,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


if __name__ == "__main__":
    print(call_llm("你好"))
