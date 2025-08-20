from langchain_community.embeddings import AzureOpenAIEmbeddings
from dotenv import load_dotenv
import os
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd

load_dotenv()

embedding_model = AzureOpenAIEmbeddings(
    deployment=os.getenv("TEXTEMBEDDING_MODEL_NAME"),
    openai_api_key=os.getenv("TEXTEMBEDDING_API_KEY"),
    azure_endpoint=os.getenv("TEXTEMBEDDING_API_BASE"),
    chunk_size=10
)

# Load and split movie list
text = open("Movies_category.txt", "r").read()
lines = text.splitlines()

# Get user query
user_input = input("Enter the type of movie you want to search: ")
query = user_input.lower()
query_vector = embedding_model.embed_query(query)

# Generate document embeddings
doc_vectors = embedding_model.embed_documents(lines)

# Calculate cosine similarity
similarity_scores = cosine_similarity([query_vector], doc_vectors)[0]

# Create dataframe (fix: use `lines` instead of `text`)
df = pd.DataFrame({
    'text': lines,
    'similarity_score': similarity_scores
})

# Sort and show top 5
ranked_df = df.sort_values(by='similarity_score', ascending=False).reset_index(drop=True)
ranked_df = ranked_df.head(5)
ranked_df['similarity_score'] = ranked_df['similarity_score'].round(4)

print("Top 5 similar movies:")
print(ranked_df)
