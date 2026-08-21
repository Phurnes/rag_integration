from dotenv import load_dotenv
load_dotenv()

import os
import shutil
import uuid
from datetime import datetime
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ============================================================
# Environment / logging
# ============================================================

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


# ============================================================
# Optional external service
#
# Used ONLY for audio transcription.
# RAG itself is completely local:
#
# PDF -> BGE-M3 -> ChromaDB -> Qwen
# ============================================================

from groq import Groq


# ============================================================
# Project imports
# ============================================================

from services.pdf_parser import parse_pdf
from services.rag_engine import RAGEngine


# ============================================================
# FastAPI
# ============================================================

app = FastAPI(
    title="Local Multi-Modal PDF RAG API",
    version="1.0.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Directories
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "uploads"
)

STATIC_DIR = os.path.join(
    BASE_DIR,
    "static",
    "media"
)

os.makedirs(
    UPLOAD_DIR,
    exist_ok=True
)

os.makedirs(
    STATIC_DIR,
    exist_ok=True
)


# ============================================================
# Static files
# ============================================================

app.mount(
    "/static/media",
    StaticFiles(
        directory=STATIC_DIR
    ),
    name="static"
)


# ============================================================
# Initialize RAG Engine
#
# Expected architecture:
#
# PDF
#   ↓
# PDF Parser
#   ↓
# BGE-M3
#   ↓
# ChromaDB
#   ↓
# Retrieval
#   ↓
# Qwen 2.5 7B
# ============================================================

print("Initializing local RAG Engine...")

rag = RAGEngine()

print("Local RAG Engine initialized successfully.")


# ============================================================
# Request models
# ============================================================

class QueryRequest(BaseModel):
    question: str


class MessageCreate(BaseModel):
    role: str
    content: str
    sources: str | None = None


# ============================================================
# In-memory conversations
#
# No:
# - authentication
# - SQL
# - Supabase
# - login
#
# Conversations disappear when backend restarts.
# ============================================================

conversations = {}

conversation_counter = 1


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "Local Multi-Modal PDF RAG API is running",
        "llm": "Qwen2.5-7B-Instruct",
        "embedding_model": "BAAI/bge-m3",
        "vector_database": "ChromaDB",
        "storage": "Local",
        "authentication": False,
        "cloudinary": False,
        "pinecone": False
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "llm": "Qwen2.5-7B-Instruct",
        "embedding_model": "BAAI/bge-m3",
        "vector_database": "ChromaDB",
        "authentication": False
    }


# ============================================================
# UPLOAD PDF
# ============================================================

@app.post("/upload")
async def upload_files(
    files: List[UploadFile] = File(...)
):

    total_chunks = 0
    results = []

    for file in files:

        # ------------------------------------------------------
        # Validate PDF
        # ------------------------------------------------------

        if not file.filename.lower().endswith(".pdf"):

            results.append({
                "filename": file.filename,
                "status": "skipped",
                "reason": "Only PDF files are supported."
            })

            continue

        # ------------------------------------------------------
        # Prevent path traversal
        # ------------------------------------------------------

        safe_filename = os.path.basename(
            file.filename
        )

        file_path = os.path.join(
            UPLOAD_DIR,
            safe_filename
        )

        # ------------------------------------------------------
        # Save PDF locally
        # ------------------------------------------------------

        try:

            with open(
                file_path,
                "wb"
            ) as buffer:

                shutil.copyfileobj(
                    file.file,
                    buffer
                )

        except Exception as e:

            results.append({
                "filename": safe_filename,
                "status": "failed",
                "reason": str(e)
            })

            continue

        # ------------------------------------------------------
        # Parse PDF
        # ------------------------------------------------------

        try:

            chunks = parse_pdf(
                file_path,
                STATIC_DIR
            )

        except Exception as e:

            results.append({
                "filename": safe_filename,
                "status": "failed",
                "reason": f"PDF parsing failed: {e}"
            })

            continue

        # ------------------------------------------------------
        # Add chunks to LOCAL ChromaDB
        # ------------------------------------------------------

        try:

            added = rag.add_chunks(
                chunks
            )

            total_chunks += added

        except Exception as e:

            results.append({
                "filename": safe_filename,
                "status": "failed",
                "reason": f"ChromaDB indexing failed: {e}"
            })

            continue

        # ------------------------------------------------------
        # File information
        # ------------------------------------------------------

        file_id = os.path.splitext(
            safe_filename
        )[0]

        file_size = os.path.getsize(
            file_path
        )

        results.append({
            "filename": safe_filename,
            "file_id": file_id,
            "size_bytes": file_size,
            "chunks_processed": added,
            "status": "success"
        })

    return {
        "message": "Upload completed",
        "processed": results,
        "total_chunks": total_chunks
    }


# ============================================================
# QUERY RAG
# ============================================================

import json
from fastapi.responses import StreamingResponse


@app.post("/query")
async def query_documents(
    request: QueryRequest
):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    sources = []
    answer_parts = []

    async for item in rag.query_stream(question):

        if item["type"] == "sources":
            sources = item["data"]

        elif item["type"] == "chunk":
            answer_parts.append(item["data"])

        elif item["type"] == "error":
            raise HTTPException(
                status_code=500,
                detail=item["data"]
            )

    answer = "".join(answer_parts)

    return JSONResponse(
        content={
            "answer": answer,
            "sources": sources
        }
    )


# ============================================================
# AUDIO TRANSCRIPTION
#
# Currently uses Groq Whisper.
#
# This does NOT affect the local RAG pipeline.
#
# Later we can replace this with local Whisper if required.
# ============================================================

@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...)
):

    temp_file = None

    try:

        temp_file = os.path.join(
            BASE_DIR,
            f"temp_{uuid.uuid4()}_{file.filename}"
        )

        # ------------------------------------------------------
        # Save temporary audio
        # ------------------------------------------------------

        with open(
            temp_file,
            "wb"
        ) as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

        # ------------------------------------------------------
        # Groq API key
        # ------------------------------------------------------

        groq_api_key = os.environ.get(
            "GROQ_API_KEY"
        )

        if not groq_api_key:

            raise HTTPException(
                status_code=500,
                detail=(
                    "GROQ_API_KEY is not configured "
                    "for audio transcription."
                )
            )

        # ------------------------------------------------------
        # Transcription
        # ------------------------------------------------------

        client = Groq(
            api_key=groq_api_key
        )

        with open(
            temp_file,
            "rb"
        ) as f:

            transcription = (
                client.audio.transcriptions.create(
                    file=(
                        file.filename,
                        f.read()
                    ),
                    model="whisper-large-v3",
                    language="en"
                )
            )

        return {
            "text": transcription.text
        }

    except HTTPException:
        raise

    except Exception as e:

        return {
            "error": str(e)
        }

    finally:

        if (
            temp_file
            and os.path.exists(temp_file)
        ):

            try:
                os.remove(temp_file)
            except Exception:
                pass


# ============================================================
# GET DOCUMENTS
#
# Reads PDFs directly from local uploads/
# ============================================================

@app.get("/documents")
async def get_documents():

    documents = []

    if not os.path.exists(
        UPLOAD_DIR
    ):

        return {
            "documents": []
        }

    for filename in os.listdir(
        UPLOAD_DIR
    ):

        if not filename.lower().endswith(".pdf"):
            continue

        file_path = os.path.join(
            UPLOAD_DIR,
            filename
        )

        try:

            stat = os.stat(
                file_path
            )

            file_id = os.path.splitext(
                filename
            )[0]

            documents.append({
                "file_id": file_id,
                "filename": filename,
                "size_bytes": stat.st_size,
                "created_at": datetime.fromtimestamp(
                    stat.st_ctime
                ).isoformat(),
                "uploader": "Local User"
            })

        except Exception:
            continue

    documents.sort(
        key=lambda x: x["created_at"],
        reverse=True
    )

    return {
        "documents": documents
    }


# ============================================================
# DELETE DOCUMENT
#
# Everything is LOCAL now.
#
# 1. Delete vectors from ChromaDB
# 2. Delete PDF
# 3. Delete local images
# ============================================================

@app.delete("/documents/{file_id}")
async def delete_document(
    file_id: str
):

    try:

        # ------------------------------------------------------
        # Delete vectors from ChromaDB
        # ------------------------------------------------------

        rag.delete_document(
            file_id
        )

        # ------------------------------------------------------
        # Delete PDF
        # ------------------------------------------------------

        pdf_path = os.path.join(
            UPLOAD_DIR,
            f"{file_id}.pdf"
        )

        if os.path.exists(
            pdf_path
        ):

            os.remove(
                pdf_path
            )

        # ------------------------------------------------------
        # Delete local image directory
        # ------------------------------------------------------

        image_dir = os.path.join(
            STATIC_DIR,
            file_id
        )

        if os.path.exists(
            image_dir
        ):

            shutil.rmtree(
                image_dir
            )

        # ------------------------------------------------------
        # Also clean old-style image files
        # ------------------------------------------------------

        if os.path.exists(
            STATIC_DIR
        ):

            for filename in os.listdir(
                STATIC_DIR
            ):

                if filename.startswith(
                    f"{file_id}_p"
                ):

                    image_path = os.path.join(
                        STATIC_DIR,
                        filename
                    )

                    try:
                        os.remove(
                            image_path
                        )
                    except Exception:
                        pass

        return {
            "message": (
                f"Document '{file_id}' "
                "deleted successfully"
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Error deleting document: {e}"
        )


# ============================================================
# ANALYTICS
# ============================================================

@app.get("/admin/analytics")
async def get_analytics():

    document_count = 0

    if os.path.exists(
        UPLOAD_DIR
    ):

        document_count = len([
            f
            for f in os.listdir(
                UPLOAD_DIR
            )
            if f.lower().endswith(".pdf")
        ])

    return {
        "total_users": 1,
        "total_conversations": len(
            conversations
        ),
        "total_documents": document_count
    }


# ============================================================
# CREATE CONVERSATION
# ============================================================

@app.post("/conversations")
def create_conversation():

    global conversation_counter

    conversation_id = conversation_counter

    conversation_counter += 1

    conversations[
        conversation_id
    ] = {
        "id": conversation_id,
        "title": "New Chat",
        "created_at": datetime.now(),
        "messages": []
    }

    return {
        "id": conversation_id,
        "title": "New Chat"
    }


# ============================================================
# GET CONVERSATIONS
# ============================================================

@app.get("/conversations")
def get_conversations():

    result = []

    for conversation in conversations.values():

        result.append({
            "id": conversation["id"],
            "title": conversation["title"],
            "created_at": conversation["created_at"]
        })

    result.sort(
        key=lambda x: x["created_at"],
        reverse=True
    )

    return result


# ============================================================
# ADD MESSAGE
# ============================================================

@app.post(
    "/conversations/{conv_id}/messages"
)
def add_message(
    conv_id: int,
    message: MessageCreate
):

    if conv_id not in conversations:

        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    conversations[
        conv_id
    ]["messages"].append({
        "role": message.role,
        "content": message.content,
        "sources": message.sources,
        "created_at": datetime.now()
    })

    return {
        "status": "ok"
    }


# ============================================================
# GET MESSAGES
# ============================================================

@app.get(
    "/conversations/{conv_id}/messages"
)
def get_messages(
    conv_id: int
):

    if conv_id not in conversations:

        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    messages = conversations[
        conv_id
    ]["messages"]

    return [
        {
            "role": message["role"],
            "content": message["content"],
            "sources": message["sources"]
        }
        for message in messages
    ]


# ============================================================
# DELETE CONVERSATION
# ============================================================

@app.delete(
    "/conversations/{conv_id}"
)
def delete_conversation(
    conv_id: int
):

    if conv_id not in conversations:

        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    del conversations[
        conv_id
    ]

    return {
        "status": "success"
    }


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )