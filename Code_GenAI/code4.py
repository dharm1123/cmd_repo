from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


prompt=PromptTemplate.from_template(
    "Tell me about {topic} in a concise manner.")

result=prompt.format(topic="Python Programming Language")
print(result)