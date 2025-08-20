import streamlit as st
from langchain.chat_models import AzureChatOpenAI
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os
from langchain.memory import ConversationSummaryBufferMemory
from langchain.chains import LLMChain

# Load environment variables
load_dotenv()

# Azure OpenAI config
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

# Define prompt
prompt = PromptTemplate.from_template("""
You are a helpful assistant that can answer questions. 
chat_history: {chat_history}
Question: {question}
Answer:""")

# Streamlit app setup
st.set_page_config(page_title="Azure GPT Chat", layout="centered")
st.title("🧠 Azure GPT Chatbot with Memory")

# Session state for memory and chat history
if "memory" not in st.session_state:
    st.session_state.memory = ConversationSummaryBufferMemory(
        llm=llm,
        max_token_limit=1000,
        return_messages=True,
        input_key="question",
        output_key="text",
        memory_key="chat_history",
    )
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Build chain
chain = LLMChain(
    llm=llm,
    prompt=prompt,
    memory=st.session_state.memory,
)

# Chat input
user_input = st.text_input("You:", placeholder="Ask me anything...", key="user_input")

# When user submits input
if user_input:
    result = chain.invoke({"question": user_input})
    st.session_state.chat_history.append(("You", user_input))
    st.session_state.chat_history.append(("Assistant", result["text"]))

# Display chat history
if st.session_state.chat_history:
    st.subheader("💬 Chat History")
    for sender, message in st.session_state.chat_history:
        st.markdown(f"**{sender}:** {message}")

# Show memory summary
with st.expander("📝 Conversation Summary"):
    st.text(st.session_state.memory.buffer)
