from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import AzureChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.chains import LLMChain
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
import os
from dotenv import load_dotenv # type: ignore

load_dotenv()

llm=AzureChatOpenAI(
    openai_api_base=os.getenv("AZURE_OPENAI_API_BASE"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    model_name="gpt-4o",
    temperature=0.9,
    top_p=0.9,
    max_tokens=100,
)

example = [
    {"question": "What is the capital of France?", "answer": "The capital of France is Paris."},
    {"question": "What is the capital of Germany?", "answer": "The capital of Germany is Berlin."},
    {"question": "What is the capital of Italy?", "answer": "The capital of Italy is Rome."},
    {"question": "What is the capital of Spain?", "answer": "The capital of Spain is Madrid."},
]


example_prompt=PromptTemplate(
    input_variables=["question", "answer"],
    template="Question: {question}\nAnswer: {answer}",
)

few_shot_prompt = FewShotPromptTemplate(
    examples=example,
    example_prompt=example_prompt,
    input_variables=["question"],
    suffix="{question}\nAnswer: ",
    prefix="You are a helpful assistant that can answer questions.",
)

formatted_prompt = few_shot_prompt.format(question="What is the capital of France?")
print(formatted_prompt)


llmchain = LLMChain(
    llm=llm,
    prompt=few_shot_prompt)

result = llmchain.invoke({"question": "What is the capital of France?"})
print(formatted_prompt)
print(result['text'])
