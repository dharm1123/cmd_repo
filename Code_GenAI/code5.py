from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


prompt=ChatPromptTemplate.from_messages([
        SystemMessage(
            content="""You are a cricket expert that provides consise answers and 
            do not answer anything apart from this topic.
            if you don't know the answer, say "I don't know sorry """
        ),
        HumanMessage(
            content="Tell me about {topic} in a consise manner in {tone}"
        ),
        AIMessage(content="{answer}"),
    ]
)
result=prompt.format(
    topic="Python Programming Language",
    tone="a friendly tone",
    answer="Python is a high-level, interpreated programming language kmown for its readability and veretility")
print(result)