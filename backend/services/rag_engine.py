import os
import json
import re
import asyncio
from typing import List, Dict, Any, AsyncGenerator

import chromadb
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama


class RAGEngine:

    def __init__(self):
        print("Initializing Local RAG Engine...")

        # ============================================================
        # PATHS
        # ============================================================

        self.base_dir = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )

        self.chroma_path = os.path.join(
            self.base_dir,
            "chroma_db"
        )

        os.makedirs(self.chroma_path, exist_ok=True)

        # ============================================================
        # CHROMA
        # ============================================================

        print("Initializing ChromaDB...")

        self.chroma_client = chromadb.PersistentClient(
            path=self.chroma_path
        )

        self.collection = self.chroma_client.get_or_create_collection(
            name="rag_documents",
            metadata={
                "hnsw:space": "cosine"
            }
        )

        print(
            f"ChromaDB ready. Existing chunks: "
            f"{self.collection.count()}"
        )

        # ============================================================
        # BGE-M3
        # ============================================================

        print("Loading BGE-M3 embedding model...")

        self.embedding_model = SentenceTransformer(
            "BAAI/bge-m3"
        )

        print(
            "BGE-M3 loaded. Dimension:",
            self.embedding_model.get_sentence_embedding_dimension()
        )

        # ============================================================
        # QWEN
        # ============================================================

        model_path = os.getenv("QWEN_MODEL_PATH")

        if not model_path:
            model_path = os.path.join(
                self.base_dir,
                "models",
                "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
            )

        model_path = os.path.abspath(model_path)

        print("Loading Qwen model from:", model_path)

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Qwen model not found at:\n{model_path}\n\n"
                "Set QWEN_MODEL_PATH in .env to the first GGUF shard."
            )

        # IMPORTANT:
        # llama.cpp automatically reads the second shard when
        # the GGUF model is split into multiple files.
        # ==============================
        # Load Qwen 2.5 7B GGUF
        # ==============================

        model_path = os.getenv(
            "QWEN_MODEL_PATH",
            os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "models",
                "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
            )
        )

        model_path = os.path.abspath(model_path)

        print(f"Loading Qwen model from: {model_path}")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Qwen model not found at: {model_path}"
            )

        # The second shard must be in the SAME directory.
        model_dir = os.path.dirname(model_path)

        second_shard = os.path.join(
            model_dir,
            "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf"
        )

        if not os.path.exists(second_shard):
            raise FileNotFoundError(
                f"Qwen second shard not found at: {second_shard}"
            )

        print("Qwen split GGUF detected:")
        print("  Shard 1:", os.path.basename(model_path))
        print("  Shard 2:", os.path.basename(second_shard))

        self.llm = Llama(
            model_path=model_path,

            # CPU
            n_gpu_layers=0,

            # Important for split GGUF
            split_mode=1,

            # Increase context from the default 512
            n_ctx=4096,

            n_batch=256,

            # Let llama.cpp determine CPU threads
            n_threads=None,
            n_threads_batch=None,

            # Memory-map the model instead of copying it
            use_mmap=True,

            # Don't lock ~4.7 GB into RAM
            use_mlock=False,

            verbose=False
        )

        print("Qwen model loaded successfully.")

        print("Qwen model loaded.")
        print("Local RAG Engine ready.")

    # ================================================================
    # TEXT NORMALIZATION
    # ================================================================

    def normalize_text(self, text: str) -> str:
        """
        Normalize whitespace without destroying Tamil Unicode text.
        """

        if not text:
            return ""

        # Do NOT use ASCII-only regex here.
        # Tamil characters must remain untouched.

        text = text.replace("\x00", " ")

        text = re.sub(
            r"[ \t]+",
            " ",
            text
        )

        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text
        )

        return text.strip()

    # ================================================================
    # CHUNKING
    # ================================================================

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 450,
        overlap: int = 80
    ) -> List[str]:

        text = self.normalize_text(text)

        if not text:
            return []

        # Keep paragraphs together where possible.
        paragraphs = [
            p.strip()
            for p in re.split(r"\n\s*\n", text)
            if p.strip()
        ]

        chunks = []
        current = ""

        for paragraph in paragraphs:

            # If paragraph itself is small enough
            if len(current) + len(paragraph) <= chunk_size:
                current = (
                    paragraph
                    if not current
                    else current + "\n\n" + paragraph
                )
                continue

            if current:
                chunks.append(current.strip())

            # Large paragraph -> sentence based splitting
            if len(paragraph) > chunk_size:

                sentences = re.split(
                    r"(?<=[.!?।！？])\s+",
                    paragraph
                )

                temp = ""

                for sentence in sentences:

                    if not sentence.strip():
                        continue

                    if len(temp) + len(sentence) <= chunk_size:
                        temp = (
                            sentence
                            if not temp
                            else temp + " " + sentence
                        )
                    else:
                        if temp:
                            chunks.append(temp.strip())

                        # Keep overlap from previous chunk
                        overlap_text = temp[-overlap:] if temp else ""

                        temp = (
                            overlap_text + " " + sentence
                        ).strip()

                if temp:
                    current = temp
                else:
                    current = ""

            else:
                current = paragraph

        if current:
            chunks.append(current.strip())

        return [
            c for c in chunks
            if len(c.strip()) >= 20
        ]

    # ================================================================
    # EMBEDDINGS
    # ================================================================

    def create_embeddings(
        self,
        texts: List[str]
    ) -> List[List[float]]:

        if not texts:
            return []

        embeddings = self.embedding_model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings.tolist()

    # ================================================================
    # ADD DOCUMENT CHUNKS
    # ================================================================

    def add_chunks(
        self,
        chunks: List[Dict[str, Any]]
    ) -> int:

        if not chunks:
            return 0

        documents = []
        metadatas = []
        ids = []

        for index, chunk in enumerate(chunks):

            text = chunk.get("text", "").strip()

            if not text:
                continue

            metadata = chunk.get(
                "metadata",
                {}
            )

            file_id = str(
                metadata.get(
                    "file_id",
                    "unknown"
                )
            )

            page_number = int(
                metadata.get(
                    "page_number",
                    0
                )
            )

            image_paths = metadata.get(
                "image_paths",
                ""
            )

            # Stable-ish unique ID
            chunk_id = (
                f"{file_id}"
                f"_page_{page_number}"
                f"_{index}"
            )

            # Chroma IDs cannot contain problematic duplicates.
            chunk_id = re.sub(
                r"[^a-zA-Z0-9_.-]",
                "_",
                chunk_id
            )

            documents.append(text)

            metadatas.append({
                "file_id": file_id,
                "page_number": page_number,
                "image_paths": str(image_paths)
            })

            ids.append(chunk_id)

        if not documents:
            return 0

        # ------------------------------------------------------------
        # Remove old vectors for these files.
        # This prevents duplicate chunks when the same PDF is uploaded
        # again.
        # ------------------------------------------------------------

        file_ids = list({
            metadata["file_id"]
            for metadata in metadatas
        })

        for file_id in file_ids:
            try:
                self.collection.delete(
                    where={
                        "file_id": file_id
                    }
                )
            except Exception:
                pass

        # ------------------------------------------------------------
        # Create embeddings
        # ------------------------------------------------------------

        embeddings = self.create_embeddings(
            documents
        )

        # ------------------------------------------------------------
        # Store locally in Chroma
        # ------------------------------------------------------------

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(
            f"Added {len(documents)} chunks to ChromaDB."
        )

        return len(documents)

    # ================================================================
    # RETRIEVAL
    # ================================================================

    def retrieve(
        self,
        question: str,
        top_k: int = 8
    ) -> List[Dict[str, Any]]:

        question = self.normalize_text(question)

        if not question:
            return []

        if self.collection.count() == 0:
            return []

        # ------------------------------------------------------------
        # Query embedding
        # ------------------------------------------------------------

        query_embedding = self.create_embeddings(
            [question]
        )[0]

        # ------------------------------------------------------------
        # Chroma semantic retrieval
        # ------------------------------------------------------------

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(
                top_k,
                self.collection.count()
            ),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved = []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for document, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):

            # cosine distance -> similarity
            similarity = 1.0 - float(distance)

            retrieved.append({
                "text": document,
                "metadata": metadata,
                "score": similarity
            })

        # ------------------------------------------------------------
        # Additional lexical signal
        #
        # Useful for:
        #   exact project names
        #   technical terms
        #   Tamil words
        #   names
        #   acronyms
        # ------------------------------------------------------------

        question_terms = set(
            re.findall(
                r"\w+",
                question.lower(),
                flags=re.UNICODE
            )
        )

        for item in retrieved:

            text_terms = set(
                re.findall(
                    r"\w+",
                    item["text"].lower(),
                    flags=re.UNICODE
                )
            )

            if question_terms and text_terms:

                overlap = len(
                    question_terms & text_terms
                ) / max(
                    len(question_terms),
                    1
                )

                item["final_score"] = (
                    0.85 * item["score"]
                    +
                    0.15 * overlap
                )

            else:
                item["final_score"] = item["score"]

        retrieved.sort(
            key=lambda x: x["final_score"],
            reverse=True
        )

        return retrieved

    # ================================================================
    # BUILD CONTEXT
    # ================================================================

    def build_context(
        self,
        retrieved: List[Dict[str, Any]]
    ) -> str:

        context_parts = []

        for index, item in enumerate(retrieved, start=1):

            metadata = item["metadata"]

            file_id = metadata.get(
                "file_id",
                "unknown"
            )

            page = metadata.get(
                "page_number",
                0
            )

            text = item["text"]

            context_parts.append(
                f"[Source {index}]\n"
                f"Document: {file_id}\n"
                f"Page: {page}\n"
                f"Content:\n{text}"
            )

        return "\n\n".join(context_parts)

    # ================================================================
    # SOURCES
    # ================================================================

    def get_sources(
        self,
        retrieved: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:

        sources = []

        seen = set()

        for item in retrieved:

            metadata = item["metadata"]

            file_id = metadata.get(
                "file_id",
                "unknown"
            )

            page_number = metadata.get(
                "page_number",
                0
            )

            key = (
                file_id,
                page_number
            )

            if key in seen:
                continue

            seen.add(key)

            image_paths = metadata.get(
                "image_paths",
                ""
            )

            images = []

            if image_paths:
                images = [
                    x.strip()
                    for x in str(
                        image_paths
                    ).split(",")
                    if x.strip()
                ]

            sources.append({
                "page_number": page_number,
                "file_id": file_id,
                "text_snippet": (
                    item["text"][:300]
                    + (
                        "..."
                        if len(item["text"]) > 300
                        else ""
                    )
                ),
                "images": images
            })

        return sources

    # ================================================================
    # PROMPT
    # ================================================================

    def build_prompt(
        self,
        question: str,
        context: str
    ) -> str:

        return f"""
You are a document question-answering assistant.

Answer the user's question using ONLY the supplied document context.

Important rules:

1. Do not invent information.
2. Do not use outside knowledge.
3. If the answer is not present in the context, say:
   "I couldn't find that information in the uploaded documents."
4. Prefer precise answers over long explanations.
5. Preserve Tamil text exactly when it appears in the documents.
6. If the question is in Tamil, answer in Tamil.
7. If the question is in English, answer in English.
8. If the question mixes Tamil and English, you may use the same mixed style.
9. Mention the relevant document and page when useful.
10. Never claim that information came from a page unless it exists in the supplied context.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
""".strip()

    # ================================================================
    # STREAM QUERY
    # ================================================================

    async def query_stream(
    self,
    question: str
) -> AsyncGenerator[Dict[str, Any], None]:

        retrieved = self.retrieve(
            question,
            top_k=8
        )

        # ------------------------------------------------------------
        # No results
        # ------------------------------------------------------------

        if not retrieved:
            yield {
                "type": "sources",
                "data": []
            }

            yield {
                "type": "chunk",
                "data": "I couldn't find that information in the uploaded documents."
            }

            return

        # ------------------------------------------------------------
        # Sources first
        # ------------------------------------------------------------

        sources = self.get_sources(retrieved)

        yield {
            "type": "sources",
            "data": sources
        }

        # ------------------------------------------------------------
        # Build context
        # ------------------------------------------------------------

        context = self.build_context(retrieved)

        prompt = self.build_prompt(
            question,
            context
        )

        # ------------------------------------------------------------
        # Qwen generation
        #
        # IMPORTANT:
        # Do NOT use the old queue + to_thread implementation.
        # Generate normally in a worker thread and return the
        # complete answer.
        # ------------------------------------------------------------

        def generate_answer():

            response = self.llm.create_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a precise multilingual "
                            "document question-answering assistant."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,
                top_p=0.9,
                max_tokens=1200,
                stream=False
            )

            choices = response.get(
                "choices",
                []
            )

            if not choices:
                return ""

            return choices[0].get(
                "message",
                {}
            ).get(
                "content",
                ""
            )

        try:

            answer = await asyncio.to_thread(
                generate_answer
            )

            if not answer:
                answer = (
                    "I couldn't generate an answer "
                    "from the uploaded documents."
                )

            yield {
                "type": "chunk",
                "data": answer
            }

        except Exception as e:

            print(
                f"Qwen generation error: {e}"
            )

            yield {
                "type": "error",
                "data": str(e)
            }

    # ================================================================
    # DELETE DOCUMENT
    # ================================================================

    def delete_document(
        self,
        file_id: str
    ) -> bool:

        try:

            self.collection.delete(
                where={
                    "file_id": file_id
                }
            )

            return True

        except Exception as e:

            print(
                f"Error deleting document "
                f"{file_id}: {e}"
            )

            return False

    # ================================================================
    # DELETE EVERYTHING
    # ================================================================

    def clear_database(self):

        try:

            self.chroma_client.delete_collection(
                "rag_documents"
            )

            self.collection = (
                self.chroma_client
                .get_or_create_collection(
                    name="rag_documents",
                    metadata={
                        "hnsw:space": "cosine"
                    }
                )
            )

            print("ChromaDB collection cleared.")

        except Exception as e:

            print(
                "Error clearing ChromaDB:",
                e
            )