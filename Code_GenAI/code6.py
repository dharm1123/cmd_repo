from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import AzureChatOpenAI
from langchain.chains import LLMChain
import os
from dotenv import load_dotenv # type: ignore

load_dotenv()

llm=AzureChatOpenAI(
    openai_api_base=os.getenv("AZURE_OPENAI_API_BASE"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    model_name="gpt-4o",
    temperature=0.7,
)


prompt=ChatPromptTemplate.from_template(
    "Tell me about {topic} in a concise manner.")

result=LLMChain(llm=llm,
                prompt=prompt)
                
input=input("Enter your topic: ")
result=result.invoke({"topic":{input}})

print(result)