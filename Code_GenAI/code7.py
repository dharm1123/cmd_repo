from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain.chains import LLMChain
import os
from dotenv import load_dotenv

load_dotenv()

llm = AzureChatOpenAI(
    openai_api_base=os.getenv("AZURE_OPENAI_API_BASE"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    model_name="gpt-4o",
    temperature=0.7,
)

prompt = ChatPromptTemplate.from_messages([
    SystemMessage(
        content="""You are a cricket expert that provides concise answers.
You should only answer questions related to cricket.
If you don't know the answer, say "I don't know, sorry." """
    ),
    HumanMessage(
        content="Tell me about {topic} in a concise manner in {tone} tone."
    )
])

topic = input("Enter the topic: ")
tone = input("Enter the tone: ")

chain = LLMChain(llm=llm, prompt=prompt)
response = chain.invoke({"topic": topic, "tone": tone})

print("\nResponse:\n", response['text'])
