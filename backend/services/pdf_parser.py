import os
import re
import fitz


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving Unicode.
    Supports English, Tamil and other Unicode text.
    """

    text = text.replace("\x00", " ")

    # Normalize spaces/tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize excessive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 300,
    overlap: int = 50
):
    """
    Split text into word-based chunks.
    Unicode safe.
    """

    words = text.split()

    if not words:
        return []

    chunks = []

    step = max(1, chunk_size - overlap)

    for start in range(0, len(words), step):

        chunk_words = words[
            start:start + chunk_size
        ]

        if not chunk_words:
            break

        chunk = " ".join(chunk_words).strip()

        if chunk:
            chunks.append(chunk)

        if start + chunk_size >= len(words):
            break

    return chunks


def parse_pdf(pdf_path: str):
    """
    Parse PDF and return chunks with metadata.
    """

    doc = fitz.open(pdf_path)

    file_id = os.path.splitext(
        os.path.basename(pdf_path)
    )[0]

    all_chunks = []

    try:

        for page_index in range(len(doc)):

            page = doc[page_index]

            page_number = page_index + 1

            # --------------------------------
            # Extract text
            # --------------------------------

            text = page.get_text("text")

            text = clean_text(text)

            # Ignore almost empty pages
            if len(text) < 10:
                continue

            # --------------------------------
            # Chunk page
            # --------------------------------

            chunks = chunk_text(
                text,
                chunk_size=300,
                overlap=50
            )

            # --------------------------------
            # Store chunks
            # --------------------------------

            for chunk_index, chunk in enumerate(chunks):

                all_chunks.append({

                    "text": chunk,

                    "metadata": {

                        "file_id": file_id,

                        "page_number": page_number,

                        "chunk_index": chunk_index

                    }

                })

    finally:

        doc.close()

    print(
        f"Parsed {file_id}: "
        f"{len(all_chunks)} chunks"
    )

    return all_chunks