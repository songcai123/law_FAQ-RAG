import os, sys
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.append(project_root)

from base.logger import logger
from helper import call_llm
from langchain_core.prompts import PromptTemplate


STRATEGY_PROMPT = PromptTemplate.from_template("""
判断这个法律问题该用哪种检索策略。按顺序看，命中一条就停。只返回策略名称。

1. 子查询检索
一句话里有两件以上要分别查的事，例如比较两种法律关系的区别，或同时问多个罪名/情形。
只有一个对象、问一个属性时，不要选这个。

2. 回溯问题检索
问题里套了很长的案情背景，真正要查的是其中一件事，需要先收成一个短问题。
句子只是稍长、但已经直接问到法律问题时，不要选这个。

3. 假设问题检索
问题比较抽象、开放，原句的说法很可能不会出现在知识库文本里，需要先写一段简短回答再检索。
「有哪些」「如何认定」「怎么处理」这类开放问题选这个，不要拆成子查询。

4. 直接检索
问题已经指向一件具体的事，知识库中很可能有对应表述，可以直接查。

只输出其中一个：直接检索、假设问题检索、子查询检索、回溯问题检索。不要解释。

问题: {query}
""")


def select_strategy(query):
    prompt = STRATEGY_PROMPT.format(query=query)
    response = call_llm(prompt)
    return response


if __name__ == "__main__":
    print(select_strategy("正当防卫和紧急避险有什么区别？"))
