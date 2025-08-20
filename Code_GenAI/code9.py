import streamlit as st
from dotenv import load_dotenv
import os
from langchain.chat_models import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains import LLMChain

# Load environment variables
load_dotenv()

# Azure OpenAI Setup
llm = AzureChatOpenAI(
    openai_api_base=os.getenv("AZURE_OPENAI_API_BASE"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    model_name="gpt-4o",
    temperature=0.9,
    top_p=0.9,
    max_tokens=100,
)

# Prompt template
prompt = PromptTemplate(
    input_variables=["input_text"],
    template="You are a helpful assistant that can answer questions. {input_text}"
)

# Streamlit page setup
st.set_page_config(page_title="Azure GPT Chat", layout="centered")
st.title("🤖 Azure GPT-4o Chatbot with Memory")

# Memory & chain setup using session state
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

if "llmchain" not in st.session_state:
    st.session_state.llmchain = LLMChain(
        llm=llm,
        prompt=prompt,
        memory=st.session_state.memory
    )

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# User input
user_input = st.text_input("You:", placeholder="Type your question here...", key="user_input")

# Process input
if user_input:
    result = st.session_state.llmchain.invoke({"input_text": user_input})
    st.session_state.chat_history.append(("You", user_input))
    st.session_state.chat_history.append(("AI", result["text"]))

# Display chat history
if st.session_state.chat_history:
    st.subheader("💬 Chat History")
    for sender, message in st.session_state.chat_history:
        st.markdown(f"**{sender}:** {message}")

# Show memory
with st.expander("🧠 Internal Memory Buffer"):
    st.text(st.session_state.memory.buffer)
