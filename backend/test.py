import os
import json
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevance, context_precision, context_recall
from services.rag_engine import RAGEngine

# Initialize your RAGEngine
rag = RAGEngine()

# Create a "Golden Dataset" (questions and ground truth answers)
test_queries = [
    {
        "question": "What is Banarasi Weaving known for?",
        "ground_truth": "Banarasi Weaving is known for its gold and silver brocade (zari), intricate patterns, and Mughal-inspired motifs."
    }
]

# Run queries against your RAG pipeline to collect outputs
data_samples = {
    "question": [],
    "answer": [],
    "contexts": [],
    "ground_truth": []
}

for item in test_queries:
    question = item["question"]
    
    # Capture sources and chunks retrieved
    context_chunks = []
    generated_answer_parts = []
    
    # Query your engine
    for line in rag.query_stream(question):
        payload = json.loads(line)
        if payload["type"] == "sources":
            # Extract retrieved texts
            context_chunks = [source["text_snippet"] for source in payload["data"]]
        elif payload["type"] == "chunk":
            generated_answer_parts.append(payload["data"])
            
    generated_answer = "".join(generated_answer_parts)
    
    data_samples["question"].append(question)
    data_samples["answer"].append(generated_answer)
    data_samples["contexts"].append(context_chunks)
    data_samples["ground_truth"].append(item["ground_truth"])

# Convert to Dataset format
dataset = Dataset.from_dict(data_samples)

# Evaluate using an LLM-as-a-judge (Ragas will use OpenAI or your Groq API)
# Ensure your environment has the GROQ_API_KEY or OPENAI_API_KEY
score = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevance, context_precision, context_recall]
)

print("RAG Accuracy Scores:")
print(score)
