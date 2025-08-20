import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain.memory import ConversationBufferMemory

# Load environment variables
load_dotenv()

# Azure LLM
llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_API_BASE"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    model_name="gpt-4o",
    temperature=0.9,
    max_tokens=100,
)

# DeepSeek via OpenAI-compatible wrapper
llm2 = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_API_BASE"),  # Custom base URL
    model="deepseek-chat",  # Adjust if different
    temperature=0.9,
    max_tokens=100,
)

# Prompt template
prompt = PromptTemplate(
    input_variables=["input"],
    template="You are a helpful assistant. Respond to: {input}"
)

# Memory setup
memory = ConversationBufferMemory()
memory.load_memory_variables({})  # Initialize memory

# Chain setup using the new Runnable approach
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

        # Get responses
        azure_response = azure_chain.invoke(user_input + str(memory.buffer))
        deepseek_response = deepseek_chain.invoke(user_input + str(memory.buffer))

        # Save context to memory (now with input and output!)
        memory.save_context(
            {"input": user_input},
            {"output": azure_response if isinstance(azure_response, str) else azure_response.get("text", "")}
        )

        print(f"\nAzure GPT-4: {azure_response['text']}")
        print("--------------------------------")
        print(f"DeepSeek: {deepseek_response['text']}")
        print("--------------------------------")
        print(memory.buffer)


if __name__ == "__main__":
    run_chat()