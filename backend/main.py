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
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# ============================================================
# Suppress TensorFlow logging warnings
# ============================================================

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ============================================================
# External services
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
    title="Multi-Modal PDF RAG API"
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
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


# ============================================================
# Initialize RAG Engine
# ============================================================

print("Initializing RAG Engine...")

rag = RAGEngine()

print("RAG Engine initialized successfully.")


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
# In-memory conversation storage
#
# No SQL / Supabase / authentication required.
#
# IMPORTANT:
# Conversations disappear when the backend restarts.
# ============================================================

conversations = {}

conversation_counter = 1


# ============================================================
# Health check
# ============================================================

@app.get("/")
def root():
    return {
        "message": "Multi-Modal PDF RAG API is running",
        "llm": "Qwen2.5-7B-Instruct",
        "llm_framework": "llama.cpp",
        "authentication": False
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm": "Qwen2.5-7B-Instruct",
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
        # Check file type
        # ------------------------------------------------------

        if not file.filename.lower().endswith(".pdf"):

            results.append(
                {
                    "filename": file.filename,
                    "status": "skipped",
                    "reason": "Only PDF files are supported."
                }
            )

            continue

        # ------------------------------------------------------
        # Save PDF
        # ------------------------------------------------------

        file_path = os.path.join(
            UPLOAD_DIR,
            file.filename
        )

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

            results.append(
                {
                    "filename": file.filename,
                    "status": "failed",
                    "reason": str(e)
                }
            )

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

            results.append(
                {
                    "filename": file.filename,
                    "status": "failed",
                    "reason": f"PDF parsing failed: {e}"
                }
            )

            continue

        # ------------------------------------------------------
        # Add chunks to Pinecone
        # ------------------------------------------------------

        try:

            added = rag.add_chunks(
                chunks
            )

            total_chunks += added

        except Exception as e:

            results.append(
                {
                    "filename": file.filename,
                    "status": "failed",
                    "reason": f"Vector indexing failed: {e}"
                }
            )

            continue

        # ------------------------------------------------------
        # File information
        # ------------------------------------------------------

        file_id = os.path.basename(
            file.filename
        ).rsplit(".", 1)[0]

        file_size = os.path.getsize(
            file_path
        )

        results.append(
            {
                "filename": file.filename,
                "file_id": file_id,
                "size_bytes": file_size,
                "chunks_processed": added,
                "status": "success"
            }
        )

    return {
        "message": "Upload completed",
        "processed": results,
        "total_chunks": total_chunks
    }


# ============================================================
# QUERY RAG
# ============================================================

@app.post("/query")
async def query_documents(
    request: QueryRequest
):

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    return StreamingResponse(
        rag.query_stream(
            request.question
        ),
        media_type="application/x-ndjson"
    )


# ============================================================
# AUDIO TRANSCRIPTION
#
# This still uses Groq Whisper.
#
# If you later want ZERO Groq,
# we can replace this with local Whisper.
# ============================================================

@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...)
):

    temp_file = None

    try:

        # ------------------------------------------------------
        # Temporary audio file
        # ------------------------------------------------------

        temp_file = os.path.join(
            BASE_DIR,
            f"temp_{uuid.uuid4()}_{file.filename}"
        )

        with open(
            temp_file,
            "wb"
        ) as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

        # ------------------------------------------------------
        # Groq Whisper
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

        # ------------------------------------------------------
        # Cleanup temporary file
        # ------------------------------------------------------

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
# No SQL required.
#
# Documents are read directly from uploads/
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

        if not filename.lower().endswith(
            ".pdf"
        ):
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

            documents.append(
                {
                    "file_id": file_id,
                    "filename": filename,
                    "size_bytes": stat.st_size,
                    "created_at": datetime.fromtimestamp(
                        stat.st_ctime
                    ).isoformat(),
                    "uploader": "Local User"
                }
            )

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
# ============================================================

@app.delete("/documents/{file_id}")
async def delete_document(
    file_id: str
):

    try:

        # ------------------------------------------------------
        # Delete from Pinecone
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
        # Delete Cloudinary images
        # ------------------------------------------------------

        try:

            import cloudinary.api

            cloudinary.api.delete_resources_by_prefix(
                f"antirag_pdf_images/{file_id}"
            )

            cloudinary.api.delete_folder(
                f"antirag_pdf_images/{file_id}"
            )

        except Exception as e:

            print(
                f"Cloudinary cleanup warning: {e}"
            )

        # ------------------------------------------------------
        # Delete local extracted images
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

        return {
            "message": (
                f"Error deleting document: {e}"
            )
        }


# ============================================================
# ANALYTICS
#
# No users/conversations SQL tables anymore.
# ============================================================

@app.get("/admin/analytics")
async def get_analytics():

    document_count = 0

    if os.path.exists(
        UPLOAD_DIR
    ):

        document_count = len(
            [
                f
                for f in os.listdir(
                    UPLOAD_DIR
                )
                if f.lower().endswith(".pdf")
            ]
        )

    return {
        "total_users": 1,
        "total_conversations": len(
            conversations
        ),
        "total_documents": document_count
    }


# ============================================================
# CREATE CONVERSATION
#
# In-memory only.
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
# GET ALL CONVERSATIONS
# ============================================================

@app.get("/conversations")
def get_conversations():

    result = []

    for conversation in conversations.values():

        result.append(
            {
                "id": conversation["id"],
                "title": conversation["title"],
                "created_at": conversation[
                    "created_at"
                ]
            }
        )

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
    ]["messages"].append(
        {
            "role": message.role,
            "content": message.content,
            "sources": message.sources,
            "created_at": datetime.now()
        }
    )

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