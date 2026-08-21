import os
import re
from typing import List, Dict, Any

import chromadb
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama


class RAGEngine:

    def __init__(self):

        print("\n================================")
        print("Initializing Local RAG Engine")
        print("================================")

        # -----------------------------------------
        # Paths
        # -----------------------------------------

        BASE_DIR = os.path.dirname(
            os.path.dirname(
                os.path.abspath(__file__)
            )
        )

        self.chroma_path = os.path.join(
            BASE_DIR,
            "data",
            "chroma"
        )

        self.model_path = os.path.join(
            BASE_DIR,
            "models",
            "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
        )

        # Create directory
        os.makedirs(
            self.chroma_path,
            exist_ok=True
        )

        # -----------------------------------------
        # Embedding model
        # -----------------------------------------

        print("\nLoading BGE-M3...")

        self.embedding_model = SentenceTransformer(
            "BAAI/bge-m3"
        )

        print("BGE-M3 loaded.")

        # -----------------------------------------
        # ChromaDB
        # -----------------------------------------

        print("\nInitializing ChromaDB...")

        self.chroma_client = chromadb.PersistentClient(
            path=self.chroma_path
        )

        self.collection = (
            self.chroma_client
            .get_or_create_collection(
                name="rag_documents"
            )
        )

        print(
            "Existing chunks:",
            self.collection.count()
        )

        # -----------------------------------------
        # Qwen
        # -----------------------------------------

        print("\nLoading Qwen...")

        print(
            "Model:",
            self.model_path
        )

        self.llm = Llama(

            model_path=self.model_path,

            n_ctx=4096,

            n_threads=os.cpu_count() or 8,

            n_batch=256,

            verbose=False

        )

        print("Qwen loaded successfully.")

        print("\n================================")
        print("Local RAG Engine Ready")
        print("================================\n")


    # =====================================================
    # ADD DOCUMENT
    # =====================================================

    def add_documents(
        self,
        chunks: List[Dict[str, Any]]
    ):

        if not chunks:
            print("No chunks to add.")
            return

        documents = []

        metadatas = []

        ids = []

        embeddings = []

        for index, item in enumerate(chunks):

            text = item["text"]

            metadata = item["metadata"]

            documents.append(text)

            metadatas.append(metadata)

            ids.append(
                f"{metadata['file_id']}_"
                f"{metadata['page_number']}_"
                f"{metadata['chunk_index']}"
            )

        print(
            f"Generating embeddings for "
            f"{len(documents)} chunks..."
        )

        embeddings = self.embedding_model.encode(
            documents,
            normalize_embeddings=True,
            show_progress_bar=True
        ).tolist()

        print("Adding to ChromaDB...")

        self.collection.upsert(

            ids=ids,

            documents=documents,

            metadatas=metadatas,

            embeddings=embeddings

        )

        print(
            f"Added {len(documents)} chunks."
        )


    # =====================================================
    # RETRIEVE
    # =====================================================

    def retrieve(
        self,
        question: str,
        top_k: int = 5
    ):

        print(
            f"\nSearching ChromaDB for:\n"
            f"{question}"
        )

        query_embedding = (
            self.embedding_model.encode(
                question,
                normalize_embeddings=True
            ).tolist()
        )

        results = self.collection.query(

            query_embeddings=[
                query_embedding
            ],

            n_results=top_k,

            include=[
                "documents",
                "metadatas",
                "distances"
            ]

        )

        retrieved = []

        documents = results.get(
            "documents",
            [[]]
        )[0]

        metadatas = results.get(
            "metadatas",
            [[]]
        )[0]

        distances = results.get(
            "distances",
            [[]]
        )[0]

        for document, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):

            # Chroma cosine distance
            score = 1 - distance

            retrieved.append({

                "text": document,

                "metadata": metadata,

                "score": score

            })

        # -----------------------------------------
        # Keyword boost
        # -----------------------------------------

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

            overlap = 0

            if question_terms:

                overlap = (
                    len(
                        question_terms &
                        text_terms
                    )
                    /
                    len(question_terms)
                )

            item["final_score"] = (
                0.85 * item["score"]
                +
                0.15 * overlap
            )

        retrieved.sort(
            key=lambda x: x["final_score"],
            reverse=True
        )

        print("\nRetrieved documents:")

        for i, item in enumerate(
            retrieved,
            start=1
        ):

            print(
                f"{i}. "
                f"Page {item['metadata']['page_number']} "
                f"Score: "
                f"{item['final_score']:.4f}"
            )

        return retrieved


    # =====================================================
    # BUILD CONTEXT
    # =====================================================

    def build_context(
        self,
        retrieved
    ):

        parts = []

        for index, item in enumerate(
            retrieved,
            start=1
        ):

            metadata = item["metadata"]

            parts.append(
                f"""
[Source {index}]
Document: {metadata.get('file_id')}
Page: {metadata.get('page_number')}

Content:
{item['text']}
""".strip()
            )

        return "\n\n".join(parts)


    # =====================================================
    # BUILD PROMPT
    # =====================================================

    def build_prompt(
        self,
        question: str,
        context: str
    ):

        return f"""
You are a local document question-answering assistant.

You MUST answer using ONLY the document context below.

Rules:

1. Do not use outside knowledge.
2. Do not invent information.
3. If the answer exists in the context, answer it directly.
4. If the answer does not exist, say:
   "I couldn't find that information in the uploaded document."
5. Answer in the same language as the question.
6. If the question is English, answer in English.
7. If the question is Tamil, answer in Tamil.
8. Keep the answer concise and accurate.
9. Do not repeat irrelevant information.
10. If the answer is clearly associated with a page, mention the page number.

DOCUMENT CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
""".strip()


    # =====================================================
    # GENERATE ANSWER
    # =====================================================

    def generate_answer(
        self,
        question: str
    ):

        # -----------------------------------------
        # Retrieve
        # -----------------------------------------

        retrieved = self.retrieve(
            question,
            top_k=5
        )

        if not retrieved:

            return {

                "answer":
                    "I couldn't find that information "
                    "in the uploaded document.",

                "sources": []

            }

        # -----------------------------------------
        # Context
        # -----------------------------------------

        context = self.build_context(
            retrieved
        )

        # -----------------------------------------
        # Prompt
        # -----------------------------------------

        prompt = self.build_prompt(
            question,
            context
        )

        print("\n================================")
        print("GENERATING ANSWER")
        print("================================")

        # -----------------------------------------
        # Qwen
        # -----------------------------------------

        result = self.llm.create_chat_completion(

            messages=[

                {
                    "role": "system",
                    "content":
                        "You are a precise document "
                        "question-answering assistant."
                },

                {
                    "role": "user",
                    "content": prompt
                }

            ],

            temperature=0.1,

            top_p=0.9,

            max_tokens=300,

            stream=False

        )

        answer = (
            result["choices"][0]["message"]["content"]
            .strip()
        )

        # -----------------------------------------
        # Sources
        # -----------------------------------------

        sources = []

        seen = set()

        for item in retrieved:

            metadata = item["metadata"]

            file_id = metadata.get(
                "file_id",
                "unknown"
            )

            page = metadata.get(
                "page_number",
                0
            )

            key = (
                file_id,
                page
            )

            if key in seen:
                continue

            seen.add(key)

            sources.append({

                "file_id": file_id,

                "page_number": page,

                "text": item["text"]

            })

        return {

            "answer": answer,

            "sources": sources

        }


    # =====================================================
    # CLEAR DATABASE
    # =====================================================

    def clear_database(self):

        self.chroma_client.delete_collection(
            "rag_documents"
        )

        self.collection = (
            self.chroma_client
            .get_or_create_collection(
                name="rag_documents"
            )
        )

        print("ChromaDB cleared.")