# Suppress TensorFlow logging warnings
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import logging
import warnings
import json
import uuid

logging.getLogger("tensorflow").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

from pinecone import Pinecone
from fastembed import TextEmbedding
from llama_cpp import Llama


class RAGEngine:

    def __init__(
        self,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2"
    ):

        # ============================================================
        # 1. INITIALIZE PINECONE
        # ============================================================

        pinecone_api_key = os.environ.get("PINECONE_API_KEY")

        if pinecone_api_key:
            try:
                pc = Pinecone(api_key=pinecone_api_key)

                index_name = os.environ.get(
                    "PINECONE_INDEX_NAME",
                    "antirag"
                )

                self.index = pc.Index(index_name)

                print(
                    f"Connected to Pinecone index: {index_name}"
                )

            except Exception as e:
                self.index = None

                print(
                    f"Warning: Failed to connect to Pinecone index. "
                    f"Error: {e}"
                )

        else:
            self.index = None

            print(
                "Warning: PINECONE_API_KEY not found. "
                "Vector DB operations will fail."
            )

        # ============================================================
        # 2. INITIALIZE EMBEDDING MODEL
        # ============================================================

        print("Loading embedding model...")

        self.encoder = TextEmbedding(
            embedding_model
        )

        print("Embedding model loaded.")

        # ============================================================
        # 3. INITIALIZE LOCAL QWEN 2.5 7B
        # ============================================================

        # Your model is split into two GGUF files.
        #
        # IMPORTANT:
        # Point llama.cpp to the FIRST shard.
        #
        # Both files MUST remain in the same directory:
        #
        # qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
        # qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf

        model_path = os.environ.get(
            "QWEN_MODEL_PATH",
            "./models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
        )

        print(
            f"Loading Qwen model from: {model_path}"
        )

        if not os.path.exists(model_path):

            raise FileNotFoundError(
                f"""
Qwen model not found at:

{model_path}

Expected files:

./models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
./models/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf

Make sure BOTH GGUF files are inside the backend/models folder.
"""
            )

        # Check that second shard also exists
        second_shard = os.path.join(
            os.path.dirname(model_path),
            "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf"
        )

        if not os.path.exists(second_shard):

            raise FileNotFoundError(
                f"""
The second Qwen GGUF shard was not found.

Expected:

{second_shard}

Both model shards must be inside the same models folder.
"""
            )

        print("Both Qwen GGUF shards found.")

        # ============================================================
        # LOAD QWEN USING LLAMA.CPP
        # ============================================================

        self.llm = Llama(

            model_path=model_path,

            # CPU threads
            n_threads=max(
                1,
                (os.cpu_count() or 4) - 1
            ),

            # Context size
            n_ctx=4096,

            # Keep llama.cpp console output quiet
            verbose=False
        )

        print(
            "Qwen 2.5 7B loaded successfully."
        )

    # ================================================================
    # ADD CHUNKS
    # ================================================================

    def add_chunks(self, chunks):

        """
        Adds PDF chunks to Pinecone.
        """

        if not chunks:
            return 0

        if not self.index:

            print(
                "Cannot add chunks: Pinecone index is unavailable."
            )

            return 0

        vectors = []

        for c in chunks:

            text = c["text"]

            metadata = dict(
                c["metadata"]
            )

            # Store original text
            metadata["text"] = text

            chunk_id = str(
                uuid.uuid4()
            )

            # Generate embedding
            embedding = list(
                self.encoder.embed([text])
            )[0].tolist()

            vectors.append(
                {
                    "id": chunk_id,
                    "values": embedding,
                    "metadata": metadata
                }
            )

        # Pinecone batch size
        batch_size = 100

        for i in range(
            0,
            len(vectors),
            batch_size
        ):

            self.index.upsert(
                vectors=vectors[
                    i:i + batch_size
                ]
            )

        print(
            f"Successfully added {len(chunks)} chunks to Pinecone."
        )

        return len(chunks)

    # ================================================================
    # QUERY STREAM
    # ================================================================

    def query_stream(
        self,
        question,
        top_k=5
    ):

        """
        Retrieves relevant PDF chunks from Pinecone
        and generates an answer using local Qwen.
        """

        # ============================================================
        # CHECK PINECONE
        # ============================================================

        if not self.index:

            yield json.dumps(
                {
                    "type": "chunk",
                    "data": (
                        "Error: Pinecone is not configured."
                    )
                },
                ensure_ascii=False
            ) + "\n"

            return

        # ============================================================
        # EMBED QUESTION
        # ============================================================

        try:

            query_embedding = list(
                self.encoder.embed([question])
            )[0].tolist()

        except Exception as e:

            yield json.dumps(
                {
                    "type": "chunk",
                    "data": (
                        f"Error generating embedding: {e}"
                    )
                },
                ensure_ascii=False
            ) + "\n"

            return

        # ============================================================
        # SEARCH PINECONE
        # ============================================================

        try:

            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )

        except Exception as e:

            yield json.dumps(
                {
                    "type": "chunk",
                    "data": (
                        f"Error querying Pinecone: {e}"
                    )
                },
                ensure_ascii=False
            ) + "\n"

            return

        matches = results.get(
            "matches",
            []
        )

        if not matches:

            yield json.dumps(
                {
                    "type": "chunk",
                    "data": (
                        "I couldn't find any relevant "
                        "information in the uploaded documents."
                    )
                },
                ensure_ascii=False
            ) + "\n"

            return

        # ============================================================
        # BUILD CONTEXT
        # ============================================================

        context_texts = []

        sources = []

        for match in matches:

            metadata = match.get(
                "metadata",
                {}
            )

            doc_text = metadata.get(
                "text",
                ""
            )

            page_num = metadata.get(
                "page_number",
                "Unknown"
            )

            file_id = metadata.get(
                "file_id",
                "Unknown"
            )

            # Full context given to Qwen
            context_texts.append(
                f"""
[Document: {file_id}]
[Page: {page_num}]

{doc_text}
""".strip()
            )

            # Images
            image_paths = []

            if metadata.get("image_paths"):

                image_paths = [
                    x.strip()
                    for x in metadata[
                        "image_paths"
                    ].split(",")
                    if x.strip()
                ]

            # Frontend source information
            sources.append(
                {
                    "page_number": page_num,

                    "file_id": file_id,

                    "text_snippet": (
                        doc_text[:150] + "..."
                        if len(doc_text) > 150
                        else doc_text
                    ),

                    "images": image_paths
                }
            )

        # ============================================================
        # COMBINE CONTEXT
        # ============================================================

        context = (
            "\n\n"
            "=================================================="
            "\n\n"
        ).join(
            context_texts
        )

        # ============================================================
        # SEND SOURCES FIRST
        # ============================================================

        yield json.dumps(
            {
                "type": "sources",
                "data": sources
            },
            ensure_ascii=False
        ) + "\n"

        # ============================================================
        # QWEN PROMPT
        # ============================================================

        prompt = f"""
You are a multilingual PDF question-answering assistant.

Answer the user's question using ONLY the information in the
provided document context.

IMPORTANT RULES:

1. Answer the user's question directly.

2. Do NOT invent information.

3. Do NOT use outside knowledge.

4. If the answer cannot be found in the context, say:
"I couldn't find the answer in the uploaded documents."

5. ALWAYS answer in the SAME LANGUAGE as the user's question.

6. English question -> English answer.

7. Tamil question -> Tamil answer.

8. Chinese question -> Chinese answer.

9. NEVER randomly switch languages.

10. Do not translate the question.

11. Do not mention the retrieval process.

12. Do not say "according to the context".

13. Do not write "Source: Page X".

14. The application already sends page/source information separately.

15. If the answer is present across multiple pages,
combine the relevant information.

16. If the source contains a Markdown table, preserve
the table format.

17. Do not create a table unless the source contains one.

18. Keep the answer clear and reasonably concise.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
""".strip()

        # ============================================================
        # GENERATE WITH LOCAL QWEN
        # ============================================================

        try:

            stream = self.llm.create_chat_completion(

                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a multilingual document "
                            "question-answering assistant. "
                            "Always answer in exactly the same "
                            "language as the user's question. "
                            "Use only the provided document context."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                temperature=0.2,

                max_tokens=512,

                stream=True
            )

            # ========================================================
            # STREAM RESPONSE
            # ========================================================

            for chunk in stream:

                choices = chunk.get(
                    "choices",
                    []
                )

                if not choices:
                    continue

                delta = choices[0].get(
                    "delta",
                    {}
                )

                content = delta.get(
                    "content"
                )

                if content:

                    yield json.dumps(
                        {
                            "type": "chunk",
                            "data": content
                        },
                        ensure_ascii=False
                    ) + "\n"

        except Exception as e:

            yield json.dumps(
                {
                    "type": "chunk",
                    "data": (
                        f"Error communicating with local "
                        f"Qwen model: {e}"
                    )
                },
                ensure_ascii=False
            ) + "\n"

    # ================================================================
    # GET ALL DOCUMENTS
    # ================================================================

    def get_all_documents(self):

        """
        Returns unique file IDs stored in Pinecone.
        """

        if not self.index:
            return []

        try:

            # all-MiniLM-L6-v2 = 384 dimensions
            dummy_vector = [0.0] * 384

            results = self.index.query(
                vector=dummy_vector,
                top_k=1000,
                include_metadata=True
            )

            file_ids = set()

            for match in results.get(
                "matches",
                []
            ):

                metadata = match.get(
                    "metadata",
                    {}
                )

                if "file_id" in metadata:

                    file_ids.add(
                        metadata["file_id"]
                    )

            return sorted(
                list(file_ids)
            )

        except Exception as e:

            print(
                f"Error getting documents: {e}"
            )

            return []

    # ================================================================
    # DELETE DOCUMENT
    # ================================================================

    def delete_document(
        self,
        file_id
    ):

        """
        Deletes all chunks belonging to a document.
        """

        if not self.index:
            return False

        try:

            self.index.delete(
                filter={
                    "file_id": file_id
                }
            )

            print(
                f"Deleted document: {file_id}"
            )

            return True

        except Exception as e:

            print(
                f"Error deleting from Pinecone: {e}"
            )

            return False