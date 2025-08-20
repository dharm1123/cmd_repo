from langchain_community.embeddings import AzureOpenAIEmbeddings
from dotenv import load_dotenv
import os
import faiss
import numpy as np

load_dotenv()


embedding_model = AzureOpenAIEmbeddings(
    deployment=os.getenv("TEXTEMBEDDING_MODEL_NAME"),
    openai_api_key=os.getenv("TEXTEMBEDDING_API_KEY"),
    azure_endpoint=os.getenv("TEXTEMBEDDING_API_BASE"),
    chunk_size=10
)


def read_file(file_path):
    text = ""
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()
    return text


def store_vector(loader_text):
    vector = embedding_model.embed_documents([loader_text])
    vector_np = np.array(vector).astype('float32')
    dimension = vector_np.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(vector_np)
    faiss.write_index(index, "faiss_vector.index")
    print("Vector stored successfully.")

file_path = "Sample.txt"
loader = read_file(file_path)
store_vector(loader)
