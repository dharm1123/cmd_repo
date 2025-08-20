import streamlit as st
from dotenv import load_dotenv
import os
from langchain.chat_models import AzureChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains import LLMChain

# Load environment variables from .env file
load_dotenv()

# Azure OpenAI setup
llm = AzureChatOpenAI(
    openai_api_base=os.getenv("AZURE_OPENAI_API_BASE"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    model_name="gpt-4o",
    temperature=0.9,
    top_p=0.9,
    max_tokens=200,
)

# Prompt template
prompt = PromptTemplate(
    input_variables=["input_text"],
    template="You are a helpful assistant that can answer questions.\n\n{input_text}"
)

# Streamlit UI setup
st.set_page_config(page_title="ChatGPT-style Assistant", layout="centered")
st.title("💬 GPT-4o Chatbot (Azure)")

# Initialize memory and chain in session_state
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )
if "chain" not in st.session_state:
    st.session_state.chain = LLMChain(
        llm=llm,
        prompt=prompt,
        memory=st.session_state.memory
    )
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages in chat bubble style
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Accept user input
user_input = st.chat_input("Type your message...")

if user_input:
    # Show user message
    st.chat_message("user").markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Generate response
    result = st.session_state.chain.invoke({"input_text": user_input})
    response = result["text"]

    # Show AI response
    st.chat_message("assistant").markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})
