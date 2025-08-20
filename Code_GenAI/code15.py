# import os
# import numpy as np
# from sentence_transformers import SentenceTransformer
# from sklearn.metrics.pairwise import cosine_similarity

# model = SentenceTransformer('all-MiniLM-L6-v2')

# metadata = {
#     "farmer.txt": "tags: agriculture, farming, crops",
#     "teacher.txt": "tags: education, teaching, learning",
#     "doctor.txt": "tags: healthcare, medicine, patient care",
#     "sports.txt": "tags: athletics, competition, fitness"
# }

# query = "What are the benefits of regular exercise?"

# docs_as_text = {filename: data.split("tags:")[1].strip() for filename, data in metadata.items()}

# doc_embeddings= model.encode(list(docs_as_text.values()))
# doc_embeddings = model.encode(list([query]))
# similaries = cosine_similarity(doc_embeddings)
# sorted_indices = np.argsort(similaries[0])[::-1]

# print("\n""Top most similar documents to the query:")
# for idx in sorted_indices:
#     filename = list(docs_as_text.keys())[idx]
#     score = similaries[0][idx]
#     print(f"{filename}: {docs_as_text[filename]} (similarity: {similaries[0][idx]:.4f})")

import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load Sentence Transformer model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Static metadata
metadata = {
    "farmer.txt": "tags: agriculture, farming, crops",
    "teacher.txt": "tags: education, teaching, learning",
    "doctor.txt": "tags: healthcare, medicine, patient care",
    "sports.txt": "tags: athletics, competition, fitness"
}

docs_as_text = {filename: data.split("tags:")[1].strip() for filename, data in metadata.items()}
doc_texts = list(docs_as_text.values())
doc_keys = list(docs_as_text.keys())
doc_embeddings = model.encode(doc_texts)

# Streamlit UI
st.title("Semantic Document Search")
st.write("Enter a query to find the most semantically similar documents.")

query = st.text_input("Enter your query:")

if query:
    query_embedding = model.encode([query])
    similarities = cosine_similarity(query_embedding, doc_embeddings)
    sorted_indices = np.argsort(similarities[0])[::-1]

    st.subheader("Top Similar Documents:")
    for idx in sorted_indices:
        filename = doc_keys[idx]
        tags = docs_as_text[filename]
        score = similarities[0][idx]
        st.write(f"**{filename}**: _{tags}_ — Similarity: `{score:.4f}`")
