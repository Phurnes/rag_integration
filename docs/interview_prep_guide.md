# DocuVision AI: Interview Preparation & Project Guide

This guide compiles everything you need to know about the **DocuVision AI (Multi-Modal Local PDF RAG Explorer)** project to explain it clearly, confidently, and technically in your software engineering or AI/LLM-related interview.

---

## 1. The 1-Minute Elevator Pitch
> *"DocuVision AI is a multi-modal, role-based Retrieval-Augmented Generation (RAG) system built to allow users to interact with complex PDF documents. Unlike traditional RAG applications that only chunk and index text, DocuVision AI actively parses the PDF layout to extract, index, and cite both text and rich visual assets (such as images, figures, and tables). The system supports user signup, login, and Role-Based Access Control (RBAC)—separating clients (search-only) from admins (upload, analytics, and delete operations). It features real-time, line-by-line streaming completions, integrated Speech-to-Text transcription via Groq Whisper, and strict layout preservation using custom markdown table prompts and scroll-lock rendering to eliminate layout shift."*

---

## 2. Architecture & Data Flow
The project is a decoupled monorepo combining a **React (Vite) frontend** and a **FastAPI (async Python) backend**.

```mermaid
graph TD
    User([User Client]) <-->|SSE NDJSON / REST API| FE[React Frontend]
    FE -->|Upload PDF| BE[FastAPI Backend]
    BE -->|PyMuPDF fitz| Parser[Multi-Modal PDF Parser]
    
    Parser -->|Extract Text Chunks| Embedding[FastEmbed Encoder]
    Parser -->|Extract Visual Assets| LocalImg[Local Media Storage]
    
    LocalImg -->|Async Upload| Cloudinary[Cloudinary Storage]
    Cloudinary -->|Return CDN URLs| Parser
    
    Embedding -->|384-Dim Vectors + Metadata| Pinecone[(Pinecone Vector DB)]
    
    User -->|Ask Question| FE
    FE -->|Query API| BE
    BE -->|Embed Query| Embedding
    Embedding -->|Cosine Similarity Query| Pinecone
    Pinecone -->|Return top_k Context & CDN URLs| BE
    BE -->|Construct System Prompt| Groq[Groq API LLaMA-3.3-70B]
    Groq -->|SSE Byte Stream| BE
    BE -->|Line-by-Line NDJSON Stream| FE
    
    subgraph Local Authentication & Relational Storage
        BE <-->|SQLAlchemy| SQLite[(SQLite DB)]
    end
```

### Ingestion Flow (PDF Upload)
1. **Upload**: An **Admin** uploads a PDF via the frontend uploader.
2. **Parsing**: PyMuPDF (`fitz`) opens the PDF page-by-page.
3. **Multi-Modal Harvesting**:
   - **Text**: Extracted and split into overlapping chunks (300 words, 50-word overlap) to maintain semantic context at chunk boundaries.
   - **Images**: Raster image blocks are extracted, saved temporarily, uploaded to **Cloudinary** (under folder `antirag_pdf_images/{file_id}`), and then deleted locally.
4. **Vector Embeddings**: Text chunks are embedded using **FastEmbed** (`all-MiniLM-L6-v2`) locally to compute 384-dimensional vectors.
5. **Database Sync**:
   - Embeddings and metadata (which includes the raw text, parent `file_id`, `page_number`, and comma-separated Cloudinary image URLs) are uploaded to **Pinecone** in batches of 100.
   - Document metadata is registered in the relational **SQLite** database via **SQLAlchemy**.

### Query & Inference Flow
1. **Query Input**: The user type-inputs a query or uses **Speech-to-Text** (which records audio in React, sends it to FastAPI, and transcribes it using Groq's **Whisper-large-v3**).
2. **Retrieval**:
   - The query text is embedded into a 384-dimensional vector using the same FastEmbed encoder.
   - Pinecone matches the query against chunks using **Cosine Similarity** (retrieving `top_k=3`).
3. **Prompt Construction**:
   - The retrieved chunks are formatted into a single context string along with page numbers.
   - Associated Cloudinary image URLs are collected into a `sources` payload.
4. **Streaming Response**:
   - The backend system prompt instructs the LLM (`llama-3.3-70b-versatile` on Groq) to strictly answer using the provided context, cite page numbers, and preserve table layouts.
   - FastAPI initiates an **unbuffered streaming NDJSON generator pipeline**.
   - The frontend decodes the stream, mapping chunk updates directly into the UI.

---

## 3. Tech Stack Breakdown

| Technology Layer | Tool / Library | Purpose |
| :--- | :--- | :--- |
| **Frontend UI** | React (Vite) + Vanilla CSS | Modern, high-performance single-page web app with customized glassmorphism aesthetics. |
| **Router** | React Router DOM v7 | Client-side page navigation and route protection. |
| **Markdown Rendering**| `react-markdown` + `remark-gfm` | Renders the LLM's responses, code syntax, and native Markdown tables into standard HTML elements. |
| **Backend Framework** | FastAPI (ASGI / Uvicorn) | High-performance, async Python web APIs. |
| **ORM / Relational DB**| SQLAlchemy + SQLite | Relational schema tracking users (credentials, salt/hashes, roles), conversations, messages, and uploaded documents. |
| **Authentication** | JWT (PyJWT) + bcrypt | Token-based security and password hashing. |
| **Embedding Engine** | FastEmbed (`all-MiniLM-L6-v2`)| Fast, local CPU-only ONNX transformer execution (384 dimensions). |
| **Vector Database** | Pinecone | Persistent cloud vector index for semantic document chunks. |
| **LLM Model Platform** | Groq API (`llama-3.3-70b-versatile`) | Ultra-low-latency high-throughput model execution. |
| **Transcription** | Groq API (`whisper-large-v3`) | Sub-second voice audio processing. |
| **Image CDN** | Cloudinary | CDN-backed storage for extracted PDF visual elements. |

---

## 4. Key Engineering Implementations & "How I Solved It"
In your interview, highlight these engineering challenges as **active achievements**:

### A. Anti-Buffering Stream Pipeline
* **Problem**: Standard web pipelines buffer HTTP chunks in network buffers. When streaming LLM outputs word-by-word, this buffering makes the response look "chunky"—blocks of text load all at once rather than showing a natural typing flow.
* **Solution**: I configured FastAPI to yield structured NDJSON (Newline-Delimited JSON) streams via a `StreamingResponse` using explicit generator iteration (`iter_lines(chunk_size=1)`). The stream sends two types of payloads:
  1. A `{"type": "sources"}` payload containing all retrieved pages, references, and Cloudinary image URLs.
  2. Sequential `{"type": "chunk"}` payloads carrying the raw tokens.
  This reduced first-token latency to **sub-100ms** and produced a smooth typing effect.

### B. Scroll-Locking & Layout Shift Prevention
* **Problem**: When streaming documents that cite image sources, rendering those images *during* the stream causes massive layout shifts. The height of the chat container changes abruptly as images load, causing the page to jump and scroll wildly.
* **Solution**: I designed a dual-phase render system:
  1. **Source Deferral**: The rich visual cards containing the images are hidden, and a simple loader is shown while the LLM is actively streaming.
  2. **Scroll Lock Anchor**: A React hook monitors the chat container and locks the viewport by running `scrollTop = scrollHeight` at every streaming update. Once the LLM sends the completion signal, the visual source cards transition into view using a CSS opacity fade-in. This guarantees UI stability.

### C. Layout Coercion (Table Preservation)
* **Problem**: Standard document parsers turn PDF tables into garbled plain text. When LLMs process this text, they cannot understand the column associations and fabricate their own summaries or generate broken formats.
* **Solution**: I solved this using **Prompt Coercion**. I configured the backend system prompt with strict layout rules:
  > *"CRITICAL RULE: If the original text in the context is formatted as a Markdown table (or visibly structured as a table), preserve that table format in your response. Do NOT create your own tables unless the data was explicitly a table in the source document."*
  
  When paired with the frontend's `remark-gfm` compiler, this forces the LLM to output accurate, clean Markdown tables that render as beautifully styled HTML tables.

### D. Secure Role-Based Access Control (RBAC)
* **Problem**: Anyone could upload random documents or delete data, polluting the vector database.
* **Solution**: I created two roles: `admin` and `client`. Admin signup is gated by a server-side `ADMIN_SECRET` environment variable. I wrote FastAPI middleware dependencies (`require_admin` and `get_current_user`) using `bcrypt` and JWT. Admin operations like `POST /upload` and `DELETE /documents/{file_id}` are strictly guarded.

---

## 5. Architectural Trade-offs & Decisions
Be ready to defend these choices if asked *“Why did you do it this way?”*:

* **Local Embeddings (FastEmbed) vs. OpenAI Embeddings API**:
  - *Trade-off*: FastEmbed runs locally on the CPU using an ONNX runtime. It is free, has zero network latency for vectorization, and requires no API keys. However, the vector dimensionality (384) is smaller than OpenAI's `text-embedding-3-small` (1536).
  - *Defense*: Using local FastEmbed keeps our vectorization costs at zero, eliminates external network requests during PDF ingestion, and achieves processing times under 15ms per chunk.
* **Groq API vs. Local Ollama (LLaMA-3)**:
  - *Trade-off*: The initial conceptual model (in the docs) was a fully offline local Ollama system. However, local LLM inference requires a dedicated GPU to meet consumer-grade latency standards. 
  - *Defense*: We pivoted to a hybrid architecture by swapping local Ollama for the Groq API (`llama-3.3-70b-versatile`). This provides lightning-fast streaming completions (over 100 tokens/sec) and allows the application to run smoothly on standard laptops without high-end GPUs.
* **SQLite vs. PostgreSQL**:
  - *Trade-off*: PostgreSQL is more scalable for production environments, but requires dedicated container setup.
  - *Defense*: We chose SQLite (via SQLAlchemy) because it requires zero configuration, stores data in a single local file (`users.db`), and supports concurrent reads, making it ideal for dev environments and quick deployments. The SQLAlchemy configuration is designed so swapping SQLite for PostgreSQL only requires updating the `DATABASE_URL` environment variable.

---

## 6. Top 10 Mock Interview Questions & Answers

### Q1: Can you explain the end-to-end RAG pipeline of your project?
* **Answer**: Yes. The backend uses PyMuPDF to extract text and images from uploaded PDFs. The text is chunked using a sliding window of 300 words with 50-word overlap. These chunks are embedded using FastEmbed (`all-MiniLM-L6-v2`) and uploaded to Pinecone alongside metadata containing page numbers and Cloudinary URLs of the extracted images. When a user asks a question, the backend embeds the query, queries Pinecone for the top 3 similar chunks, constructs a prompt forcing layout preservation and page citations, and sends this to the Groq API (`llama-3.3-70b-versatile`) which streams the answer back as NDJSON.

### Q2: How does your system handle PDF images and visual tables?
* **Answer**: During the ingestion phase, PyMuPDF identifies raster graphics on each page. The parser extracts the raw bytes of these images, saves them temporarily to disk, and uploads them asynchronously to Cloudinary. The secure CDN URL is returned and linked to the corresponding page's text chunks in the vector metadata. When a chunk is retrieved, the frontend extracts these image URLs from the source metadata and renders them inside a scroll-locked, fade-in visual panel, allowing the user to view the actual figures and charts alongside the answer.

### Q3: Why did you use FastEmbed instead of OpenAI for embeddings?
* **Answer**: FastEmbed is an open-source, CPU-optimized library that runs local ONNX models. By using FastEmbed's `all-MiniLM-L6-v2`, we avoid paying for an API for embeddings, prevent sending raw chunks over the network before filtering, and achieve very low embedding latency (under 15ms per chunk) directly on host hardware.

### Q4: How is real-time streaming implemented from backend to frontend?
* **Answer**: I bypassed default network buffering by writing an unbuffered generator stream in FastAPI. The API returns a `StreamingResponse` using the `application/x-ndjson` content type. The generator yields a JSON line specifying the sources first, followed by sequential JSON lines containing LLM token updates. In the React frontend, I used the Streams API (`response.body.getReader()`) and a `TextDecoder` to parse the stream line-by-line as it arrives, updating the message state in real-time.

### Q5: How did you solve browser scroll jumping and layout shift during streaming?
* **Answer**: Streaming text combined with loading images causes the chat window's height to fluctuate rapidly, resulting in layout shift. I resolved this using two methods: **Source Deferral** and **Scroll Locking**. During active streaming, the source card containing images is hidden, and a placeholder loader is shown to maintain layout stability. Concurrently, a React hook locks the scroll bar to the bottom of the container via `scrollTop = scrollHeight`. Once the stream completes, the images are displayed with a smooth CSS transition.

### Q6: How does the LLM know to output tables correctly?
* **Answer**: I used **prompt engineering constraints** (layout coercion). The system prompt instructs the LLM that if the retrieved text from the PDF was originally formatted as a table, it must preserve that exact tabular layout using standard Markdown tables. On the client side, the message content is compiled through `react-markdown` and the `remark-gfm` (GitHub Flavored Markdown) plugin, which automatically renders the markdown table syntax into clean HTML tables.

### Q7: What authentication system did you design?
* **Answer**: I implemented a token-based authentication system using JSON Web Tokens (JWT) and `bcrypt` for secure password hashing. The database holds a relational `User` table with a custom `role` field (`client` or `admin`). To prevent unauthorized registration of admin accounts, a sign-up request with an `admin` role is validated against an `ADMIN_SECRET` environment variable.

### Q8: How did you manage document deletions in the database and vector space?
* **Answer**: When an admin deletes a document:
  1. The API deletes vector entries from Pinecone using metadata filtering (e.g., `filter={"file_id": file_id}`).
  2. The document metadata is removed from the SQLite database.
  3. The raw PDF is deleted from local backend storage.
  4. A Cloudinary API call is triggered to delete all images in the folder `antirag_pdf_images/{file_id}`.
  5. Any local extracted images in the static staging folder are removed.
  This ensures that no orphaned files or embeddings remain in the system.

### Q9: How does the Speech-to-Text feature work?
* **Answer**: The frontend captures the user's voice using the browser-native `MediaRecorder` API and compiles the audio packets into a `Blob`. This blob is sent to the `/transcribe` endpoint of the FastAPI backend. The backend saves the audio temporarily, sends it to the Groq Whisper API (`whisper-large-v3`), deletes the temporary file, and returns the transcribed text, which is then populated in the React chat input field.

### Q10: What are the main bottlenecks of this project, and how would you optimize them for production?
* **Answer**: The primary bottlenecks are:
  1. **Image Association**: Currently, images are associated with a whole page rather than a specific text chunk. In production, I would use layout detection models like LayoutLM or YOLO to identify coordinates of text and figures, binding images directly to the closest semantic text block.
  2. **Relational Database Scalability**: SQLite is local-first. I would migrate to PostgreSQL (which is already supported via SQLAlchemy in the code) to support high concurrent writes and multi-user transactional stability.
  3. **Embedding Vector Size**: `all-MiniLM-L6-v2` is 384-dimensional. While fast, it may lack representation power for highly technical medical or legal PDFs. I would migrate to a larger local model like `bge-large-en-v1.5` (1024 dimensions) or a cloud embedding API if computing resources allow.
