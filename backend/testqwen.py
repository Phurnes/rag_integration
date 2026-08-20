from pathlib import Path
from llama_cpp import Llama

BASE_DIR = Path(__file__).resolve().parent

model_path = (
    BASE_DIR
    / "models"
    / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
)

print("Loading Qwen2.5-7B...")
print(f"Model: {model_path}")

llm = Llama(
    model_path=str(model_path),
    n_ctx=4096,
    n_threads=8,
    n_gpu_layers=0,
    verbose=True
)

print("\nModel loaded!")
print("Sending Tamil question...\n")

response = llm.create_chat_completion(
    messages=[
        {
            "role": "system",
            "content": "You are a helpful Tamil and English assistant."
        },
        {
            "role": "user",
            "content": "வணக்கம்! தமிழில் உங்களைப் பற்றி ஒரு சிறிய அறிமுகம் கொடுக்கவும்."
        }
    ],
    temperature=0.2,
    max_tokens=200
)

answer = response["choices"][0]["message"]["content"]

print("Qwen response:")
print(answer)