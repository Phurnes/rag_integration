# Detailed Technical Project Report: Multi-Modal Local PDF RAG Explorer

This document provides a comprehensive technical overview of the architecture, database schema, service logic, API endpoints, frontend design, and configuration parameters of the **Multi-Modal Local PDF RAG Explorer** system. It is designed to serve as an exhaustive reference document for academic writing, system audits, or future engineering extensions.

---

## 1. Directory and File Hierarchy

The project is structured as a decoupled monorepo containing a Python backend server and a React single-page frontend:

```text
antirag/
├── backend/
│   ├── services/
│   │   ├── pdf_parser.py       # Handles document layout parsing and media extraction
│   │   └── rag_engine.py       # Integrates embedding generation, vector DB, and Groq LLM
│   ├── uploads/                # Directory for storing uploaded PDFs
│   ├── static/media/           # Directory for transient media staging
│   ├── users.db                # SQLite database for relational tables
│   ├── .env                    # System API keys and configurations
│   ├── auth.py                 # JWT, hashing, and RBAC middleware
│   ├── database.py             # SQLAlchemy configuration and database connection engine
│   ├── main.py                 # FastAPI routing, endpoints, and middleware settings
│   ├── models.py               # SQLAlchemy schema definitions for SQLite
│   ├── requirements.txt        # Python dependency manifest
│   └── test.py                 # Empty workspace script for tests
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── ChatInterface.jsx   # Interactive streaming UI, references, and speech recognition
│   │   │   ├── ProtectedRoute.jsx  # Client-side router protection (RBAC checks)
│   │   │   └── Uploader.jsx        # Drag-and-drop file ingestion module
│   │   ├── context/
│   │   │   └── AuthContext.jsx     # Global user identity, token, and role store
│   │   ├── pages/
│   │   │   ├── AdminPanel.jsx      # Admin dash for document uploads and system analytics
│   │   │   ├── ClientPanel.jsx     # Client dash for conversation routing
│   │   │   ├── Login.jsx           # User sign-in page
│   │   │   └── Signup.jsx          # User signup page
│   │   ├── styles/                 # Theme layouts and visual stylings
│   │   ├── App.css                 # Local CSS tweaks
│   │   ├── index.css               # Core styling tokens, animations, and glassmorphism
│   │   ├── App.jsx                 # Client-side routing entry point
│   │   └── main.jsx                # React DOM mount script
│   ├── package.json            # npm package dependencies
│   ├── README.md               # Quick setup instructions
│   └── vite.config.js          # Vite build config
├── start.bat                   # Multithreaded dev environment bootstrapping script
└── netlify.toml                # Netlify SPA redirect configurations
```

---

## 2. Database Specifications

The system utilizes a hybrid database architecture: **relational database (SQLite via SQLAlchemy)** for structured user sessions and document metadata, and a **vector database (Pinecone)** for high-dimensional semantic search.

### 2.1 Relational SQL Database (SQLite)
The relational schema is configured in `backend/models.py` and maps four main entities:

```mermaid
erDiagram
    USERS ||--o{ DOCUMENTS : "uploads"
    USERS ||--o{ CONVERSATIONS : "owns"
    CONVERSATIONS ||--o{ MESSAGES : "contains"
    
    USERS {
        int id PK
        string username UNIQUE
        string hashed_password
        string role "admin / client"
    }
    DOCUMENTS {
        int id PK
        string file_id UNIQUE
        string filename
        int uploader_id FK
        int size_bytes
        datetime created_at
    }
    CONVERSATIONS {
        int id PK
        int user_id FK
        string title
        datetime created_at
    }
    MESSAGES {
        int id PK
        int conversation_id FK
        string role "user / bot"
        string content
        string sources "JSON string"
        datetime created_at
    }
```

#### Class definitions (`backend/models.py`):
1. **User**:
   - `id` (Integer, Primary Key, Indexed): Unique ID.
   - `username` (String, Unique, Indexed): Log-in credential.
   - `hashed_password` (String): Secure salted password string.
   - `role` (String, Default: "client"): Defines access privileges (`admin` or `client`).
2. **Document**:
   - `id` (Integer, Primary Key): Primary key.
   - `file_id` (String, Unique, Indexed): Generated file ID (typically matches the base name of the uploaded PDF).
   - `filename` (String): Original uploaded file name.
   - `uploader_id` (Integer, Foreign Key pointing to `users.id`): References the Admin user who uploaded it.
   - `size_bytes` (Integer): Size of the PDF on disk.
   - `created_at` (DateTime, Default: UTC Now): Upload timestamp.
3. **Conversation**:
   - `id` (Integer, Primary Key): Primary key.
   - `user_id` (Integer, Foreign Key pointing to `users.id`): Identity of the user who owns this chat history.
   - `title` (String, Default: "New Chat"): Autogenerated conversation title.
   - `created_at` (DateTime, Default: UTC Now): Creation timestamp.
   - `messages`: Back-populating relationship to `Message` model.
4. **Message**:
   - `id` (Integer, Primary Key): Primary key.
   - `conversation_id` (Integer, Foreign Key pointing to `conversations.id`): ID of parent chat.
   - `role` (String): Message author type (`user` or `bot`).
   - `content` (String): Text content of the query or completion.
   - `sources` (String, Nullable): JSON string array representing retrieved chunks, page numbers, and image citations.
   - `created_at` (DateTime): Message creation timestamp.

### 2.2 Vector Database (Pinecone)
The semantic search space maps query embeddings to document chunks. 
- **Index Dimensions**: $384$ (aligned with the `all-MiniLM-L6-v2` dense vector model).
- **Distance Metric**: Cosine Similarity.
- **Metadata Payload**: Stored inside each vector record as a key-value dictionary:
  - `file_id`: Links the vector chunk back to the `documents` SQL table.
  - `page_number`: Stores the page index within the original PDF.
  - `image_paths`: Cloudinary URL string concatenation containing images harvested from the host page.
  - `text`: The raw text chunk itself (retrieved during RAG to populate the LLM context prompt).

---

## 3. Backend Services and Execution Pipelines

### 3.1 PDF Parser (`backend/services/pdf_parser.py`)
This service parses unstructured documents into structured segments. The pipeline performs the following steps:
1. **Document Ingestion**: PyMuPDF opens the PDF file, establishing an iterator over page indices.
2. **Visual Ingestion & Cloud Upload**:
   - For each page, `page.get_images()` extracts active raster graphic blocks.
   - Extracted images are staged locally using the naming pattern `{file_id}_p{page_num}_i{img_index}.{extension}`.
   - The file is uploaded to Cloudinary into a folder prefixed as `antirag_pdf_images/{file_id}/`.
   - Upon upload, the local staged file is immediately deleted, and the secure Cloudinary HTTPS URL is cached.
3. **Word-Overlapping Chunking**:
   - The plain text is extracted from each page using PyMuPDF’s `get_text("text")`.
   - Text is tokenized into word lists. A sliding window builds chunks using a size of 300 words and an overlap of 50 words:
     $$\text{Stride} = \text{Chunk Size} - \text{Overlap} = 250\text{ words}$$
   - This ensures semantic concepts are not broken at chunk edges.
4. **Output Dictionary**:
   - Returns a array of dictionaries containing the parsed text alongside their metadata bundle (`file_id`, `page_number`, `image_paths`).

### 3.2 RAG Engine (`backend/services/rag_engine.py`)
The RAG Engine manages interactions with the Pinecone Vector Database and the Groq LLM completion API.

1. **Embedding Model**: Initialized via FastEmbed (`TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")`). It runs locally on the CPU using the optimized ONNX runtime.
2. **Chunk Indexing (`add_chunks`)**:
   - Encodes text chunks into list-based embeddings.
   - Pairs embeddings with metadata and a unique `uuid.uuid4()` ID.
   - Batches vector uploads to Pinecone in groups of 100 vectors to prevent request timeouts.
3. **Retrieval (`query_stream`)**:
   - Embeds user query $Q$ into a 384-dimension vector.
   - Queries the Pinecone Index with `include_metadata=True` and a default `top_k=3`.
   - Extracts retrieved contexts, compiling metadata into a `sources` reference list.
4. **Streaming Inference Pipeline**:
   - Formulates system prompt combining the retrieved context texts and the user question.
   - Calls the Groq API stream endpoint (`llama-3.3-70b-versatile`) with `stream=True`.
   - Yields the output as newline-separated NDJSON chunks.

---

## 4. REST and Streaming API Endpoints (`backend/main.py`)

All API routes are orchestrated through FastAPI and secured using standard HTTP Bearer token dependency checks (`jwt` + `bcrypt`).

### 4.1 Authentication Endpoints
* **`POST /signup`**:
  - *Request Body*: `UserCreate` (username, password, role, admin_secret).
  - *Behavior*: Validates unique usernames. If `role` is set to "admin", it checks the input `admin_secret` against the environmental variable `ADMIN_SECRET`. Passwords are encrypted using bcrypt:
    $$\text{hashed\_password} = \text{bcrypt.hashpw}(\text{plain\_password}, \text{salt})$$
  - *Response*: Issues a JWT access token containing the username and user role.
* **`POST /login`**:
  - *Request Body*: OAuth2PasswordRequestForm.
  - *Behavior*: Validates username and checks password verification.
  - *Response*: Issues a JWT access token.

### 4.2 Document Operations (Requires Admin Role)
* **`POST /upload`**:
  - *Form Data*: List of PDF files.
  - *Behavior*: Copies the uploaded file to `./uploads/`, parses pages and images via `parse_pdf`, generates embeddings, and upserts them to Pinecone. Registers the document metadata in the SQLite `documents` table.
  - *Response*: List of processed documents and total vector chunks generated.
* **`DELETE /documents/{file_id}`**:
  - *Path Variable*: `file_id` (string).
  - *Behavior*: Deletes vector chunks inside Pinecone matching the `file_id` prefix filter. Removes database records from SQLite. Deletes the physical file in `./uploads/`. Calls Cloudinary to delete all hosted image assets matching the folder path `antirag_pdf_images/{file_id}`.
  - *Response*: Status message indicating deletion success.

### 4.3 Chat and Messaging Endpoints (Requires Client/Admin Role)
* **`GET /documents`**:
  - *Behavior*: Returns list of documents uploaded, sorted by creation timestamp.
* **`POST /conversations`**:
  - *Behavior*: Allocates a new entity in the `conversations` SQLite table linked to the current user ID.
  - *Response*: A JSON dictionary including the conversation ID and title.
* **`GET /conversations`**:
  - *Behavior*: Retrieves all conversations belonging to the authenticated user.
* **`DELETE /conversations/{conv_id}`**:
  - *Behavior*: Deletes the conversation and its associated messages.
* **`POST /conversations/{conv_id}/messages`**:
  - *Request Body*: `MessageCreate` (role, content, sources).
  - *Behavior*: Records a new chat message in SQLite.
* **`GET /conversations/{conv_id}/messages`**:
  - *Behavior*: Retrieves the sorted message transcript for the chat container.
* **`POST /query`**:
  - *Request Body*: `QueryRequest` (question).
  - *Behavior*: Passes query to `rag.query_stream()`. Wraps output generator inside a `StreamingResponse` with media type `application/x-ndjson`.

### 4.4 Speech-to-Text Endpoint
* **`POST /transcribe`**:
  - *Request Body*: Audio file stream.
  - *Behavior*: Saves audio locally as a temporary file. Calls Groq's API utilizing the `whisper-large-v3` model to perform speech transcription. Cleans up the temporary file immediately.
  - *Response*: Transcribed text string.

### 4.5 Analytics Endpoint (Requires Admin Role)
* **`GET /admin/analytics`**:
  - *Behavior*: Performs total database counts across the tables `users`, `conversations`, and `documents` to return global usage metrics.

---

## 5. Frontend Architecture and Component Logic

The frontend utilizes **Vite** as a module packager, **React Router DOM v7** for URL page state transitions, and custom **Vanilla CSS** styling.

### 5.1 AuthContext (`frontend/src/context/AuthContext.jsx`)
Maintains global authentication state.
- **State variables**:
  - `user`: Decoded JWT payloads (username, role).
  - `token`: Bearer JWT token string.
  - `loading`: Boolean state indicating if authentication state is loading.
- **Persistence**: Synchronizes local state variables with browser `localStorage`. On mounting, it checks if `token` and `user` keys exist in storage to prevent re-authentication.

### 5.2 ChatInterface Component (`frontend/src/components/ChatInterface.jsx`)
The core chat component. Key algorithms and operations include:

1. **Speech-to-Text Input**:
   - Integrates browser-native `MediaRecorder` API.
   - Recording captures raw audio packets into a `Blob`.
   - On capture completion, the recording is packaged into `FormData` and sent to the `/transcribe` endpoint. The transcribed text is then automatically appended to the user input field.
2. **Real-time SSE Stream Reader**:
   - Queries `/query` utilizing the `fetch` API.
   - Sets reader pointer:
     ```javascript
     const reader = response.body.getReader();
     const decoder = new TextDecoder("utf-8");
     ```
   - Standard NDJSON lines are parsed chunk by chunk. The parser separates `"sources"` objects (containing pages and Cloudinary references) from `"chunk"` objects (which represent text streams).
3. **Dynamic Viewport Scroll Locking**:
   - Ref pointer anchors to bottom of scroll elements.
   - During active streaming, the container height updates frequently. The frontend forces scroll height alignment:
     $$\text{scrollTop} = \text{scrollHeight}$$
   - Displays sources only after the stream finishes, avoiding abrupt height shifts and layout page jumps.

### 5.3 Uploader Component (`frontend/src/components/Uploader.jsx`)
- Leverages `react-dropzone` hooks.
- Accepts PDF drag-and-drop actions.
- Packages files inside a multi-file `FormData` element.
- Performs POST requests to the `/upload` API endpoint, displaying upload progress.

### 5.4 Page Elements
- **Login / Signup**: Traditional forms validating credential entries, interfacing with backend authentication routes.
- **ClientPanel**: Provides user interface layout, binding the navigation sidebar list (loaded from `/conversations` routes) to the active `ChatInterface` workspace.
- **AdminPanel**: Splits UI into three zones: a header card printing system metrics (queried from `/admin/analytics`), a file drop zone (`Uploader.jsx`), and a table detailing documents stored in the database, complete with individual document deletion triggers.

---

## 6. Environment Configurations

All system variables are configured inside `backend/.env`:

* **`GROQ_API_KEY`**: Authenticates requests to Groq Cloud API endpoints for access to `llama-3.3-70b-versatile` LLM completions and `whisper-large-v3` audio transcription.
* **`PINECONE_API_KEY`**: API key to authenticate indexing, deletion, and query transactions to the remote Pinecone server.
* **`PINECONE_INDEX_NAME`**: Targeted index identifier (Default: `antirag`).
* **`CLOUDINARY_URL`**: Credentials URL configuring Cloudinary SDK wrappers to connect, authenticate, and upload harvested PDF figures.
* **`DATABASE_URL`** *(Optional)*: SQLAlchemy database connection URI (Defaults to local file SQLite: `sqlite:///./users.db`).
* **`ADMIN_SECRET`** *(Optional)*: Secret string required on user registration to assign admin roles (Defaults to: `superadmin123`).
