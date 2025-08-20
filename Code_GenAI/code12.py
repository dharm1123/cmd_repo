from langchain.embeddings import AzureOpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

embedding_model = AzureOpenAIEmbeddings(
    deployment=os.getenv("TEXTEMBEDDING_MODEL_NAME"),  # This is your deployment name in Azure
    openai_api_key=os.getenv("TEXTEMBEDDING_API_KEY"),
    azure_endpoint=os.getenv("TEXTEMBEDDING_API_BASE"),
    chunk_size=10
)

text = "Hello This is sample Embedding Model"
# text = open("Sample.txt", "r").read()  # Read text from a file
embeddings = embedding_model.embed_query(text)
print("Text: ", text)
print("Embeddings: ", embeddings)
print("Embedding Shape: ", len(embeddings))