from services.rag_engine import RAGEngine

print("Creating RAG engine...")
rag = RAGEngine()

question = "What is the problem statement of RICA - THE EDU-ROBOT?"

print("\nGetting embeddings and retrieving documents...")

query_embedding = rag.embedding_model.encode(
    question,
    normalize_embeddings=True
).tolist()

results = rag.collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

documents = results["documents"][0]

print("\nRetrieved documents:")
for i, doc in enumerate(documents, 1):
    print(f"\n--- DOCUMENT {i} ---")
    print(doc[:1000])

context = "\n\n".join(documents)

prompt = f"""<|im_start|>system
You are a helpful document question-answering assistant.

Answer the user's question using ONLY the provided document context.
If the answer is not present in the context, say that it is not available in the document.

<|im_end|>
<|im_start|>user
Context:
{context}

Question:
{question}
<|im_end|>
<|im_start|>assistant
"""

print("\n==============================")
print("GENERATING ANSWER...")
print("==============================\n")

response = rag.llm(
    prompt,
    max_tokens=300,
    temperature=0.1,
    stop=["<|im_end|>", "<|endoftext|>"]
)

print("\n==============================")
print("ANSWER:")
print("==============================")
print(response["choices"][0]["text"])