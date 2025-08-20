import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Load environment variables
load_dotenv()

# Azure LLM
llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_API_BASE"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    model_name="gpt-4",
    temperature=0.9,
    max_tokens=100,
)

# DeepSeek via OpenAI-compatible wrapper
llm2 = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_API_BASE"),
    model="DeepSeek-R1-0528",
    temperature=0.9,
    max_tokens=100,
)

# Prompt template
prompt = PromptTemplate(
    input_variables=["input"],
    template="You are a helpful assistant. Respond to: {input}"
)

# Simple chain without memory
def setup_chain(llm):
    return (
        {"input": RunnablePassthrough()}
        | prompt
        | llm
    )

# Initialize both chains
azure_chain = setup_chain(llm)
deepseek_chain = setup_chain(llm2)

# Main Chat Loop
def run_chat():
    print("Dual-Model Chatbot (Type 'exit' to quit)\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            break
        
        # Get responses without any memory context
        azure_response = azure_chain.invoke(user_input)
        deepseek_response = deepseek_chain.invoke(user_input)
        
        print(f"\nAzure GPT-4: {azure_response.content}")
        print("--------------------------------")
        print(f"DeepSeek: {deepseek_response.content}\n")

if __name__ == "__main__":
    run_chat()