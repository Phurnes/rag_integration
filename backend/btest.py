from dotenv import load_dotenv
load_dotenv()

import time
import os
import fitz  # PyMuPDF
import cloudinary
import cloudinary.uploader
from fastembed import TextEmbedding
from pinecone import Pinecone
import uuid

# Setup test targets
PDF_PATH = "uploads/Traditional Weaving in India article word.pdf"
STATIC_DIR = "./static/media"
os.makedirs(STATIC_DIR, exist_ok=True)

print("--- Starting Latency Benchmarking (12-Page PDF) ---")

# Step 1: Text & Image Extraction (PyMuPDF)
start_time = time.perf_counter()
doc = fitz.open(PDF_PATH)
file_id = os.path.basename(PDF_PATH).split('.')[0]
all_chunks = []
extracted_images = []

for page_num in range(len(doc)):
    page = doc[page_num]
    text = page.get_text("text").strip()
    image_list = page.get_images(full=True)
    
    for img_index, img in enumerate(image_list, start=1):
        xref = img[0]
        try:
            base_image = doc.extract_image(xref)
            image_filename = f"{file_id}_p{page_num + 1}_i{img_index}.{base_image['ext']}"
            image_path = os.path.join(STATIC_DIR, image_filename)
            with open(image_path, "wb") as f:
                f.write(base_image["image"])
            extracted_images.append(image_path)
        except Exception:
            pass
extract_time = time.perf_counter() - start_time
print(f"1. Text & Image Extraction (PyMuPDF): {extract_time:.2f} s")

# Step 2: Image Upload to Cloud (Cloudinary)
start_time = time.perf_counter()
cloudinary_urls = []
for img_path in extracted_images:
    if os.path.exists(img_path):
        upload_result = cloudinary.uploader.upload(img_path, folder=f"benchmark_images/{file_id}")
        cloudinary_urls.append(upload_result["secure_url"])
        os.remove(img_path)  # Cleanup
upload_time = time.perf_counter() - start_time
print(f"2. Image Upload to Cloud (Cloudinary): {upload_time:.2f} s")

# Step 3: Vector Embedding Generation (FastEmbed)
start_time = time.perf_counter()
encoder = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
# Mocking a realistic layout chunk count (e.g., 30 chunks from a 12-page document)
mock_chunks = [f"This is sample text chunk number {i} from page {i//3 + 1} of the benchmark PDF document." for i in range(30)]
embeddings = []
for text in mock_chunks:
    embedding = list(encoder.embed([text]))[0].tolist()
    embeddings.append(embedding)
embedding_time = time.perf_counter() - start_time
print(f"3. Vector Embedding Generation (FastEmbed): {embedding_time:.2f} s")

# Step 4: Vector Indexing (Pinecone Upsert)
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index = pc.Index(os.environ.get("PINECONE_INDEX_NAME", "antirag"))

start_time = time.perf_counter()
vectors = []
for i, emb in enumerate(embeddings):
    vectors.append({
        "id": str(uuid.uuid4()),
        "values": emb,
        "metadata": {"file_id": file_id, "text": mock_chunks[i]}
    })
# Upsert vectors
index.upsert(vectors=vectors)
indexing_time = time.perf_counter() - start_time
print(f"4. Vector Indexing (Pinecone Upsert): {indexing_time:.2f} s")
print("--- Benchmarking Complete ---")
