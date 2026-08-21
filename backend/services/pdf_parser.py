import os
import re
import fitz  # PyMuPDF


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving Unicode characters
    such as Tamil, English, numbers, and punctuation.
    """
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50):
    """
    Unicode-safe chunking.

    Uses whitespace boundaries rather than character slicing,
    so Tamil/English Unicode characters are not broken.
    """
    words = text.split()

    if not words:
        return []

    chunks = []
    step = max(1, chunk_size - overlap)

    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            break

        chunk = " ".join(chunk_words).strip()

        if chunk:
            chunks.append(chunk)

        if start + chunk_size >= len(words):
            break

    return chunks


def parse_pdf(pdf_path: str, static_dir: str = None):
    """
    Parse a PDF locally.

    Extracts:
        - text
        - page number
        - local image paths

    No Cloudinary.
    No external image upload.
    """

    doc = fitz.open(pdf_path)

    file_id = os.path.splitext(
        os.path.basename(pdf_path)
    )[0]

    all_chunks = []

    # Local image directory
    if static_dir:
        image_dir = os.path.join(static_dir, file_id)
        os.makedirs(image_dir, exist_ok=True)
    else:
        image_dir = None

    try:

        for page_num in range(len(doc)):

            page = doc[page_num]

            # --------------------------------------------------
            # 1. Extract text
            # --------------------------------------------------

            text = page.get_text("text")
            text = clean_text(text)

            # --------------------------------------------------
            # 2. Extract images locally
            # --------------------------------------------------

            saved_images = []

            image_list = page.get_images(full=True)

            for img_index, img in enumerate(
                image_list,
                start=1
            ):

                xref = img[0]

                try:

                    base_image = doc.extract_image(xref)

                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]

                    if image_dir:

                        image_filename = (
                            f"{file_id}"
                            f"_p{page_num + 1}"
                            f"_i{img_index}"
                            f".{image_ext}"
                        )

                        image_path = os.path.join(
                            image_dir,
                            image_filename
                        )

                        with open(
                            image_path,
                            "wb"
                        ) as f:

                            f.write(image_bytes)

                        # Store relative path.
                        # This can later be converted into
                        # a frontend URL.
                        relative_path = os.path.relpath(
                            image_path,
                            static_dir
                        )

                        saved_images.append(
                            relative_path.replace("\\", "/")
                        )

                except Exception as e:

                    print(
                        f"Error extracting image "
                        f"{img_index} on page "
                        f"{page_num + 1}: {e}"
                    )

            # --------------------------------------------------
            # 3. Ignore pages with almost no text
            # --------------------------------------------------

            if len(text) < 10:
                continue

            # --------------------------------------------------
            # 4. Create chunks
            # --------------------------------------------------

            text_chunks = chunk_text(
                text,
                chunk_size=300,
                overlap=50
            )

            # --------------------------------------------------
            # 5. Store metadata
            # --------------------------------------------------

            for chunk_index, chunk in enumerate(
                text_chunks
            ):

                chunk_data = {

                    "text": chunk,

                    "metadata": {

                        "file_id": file_id,

                        "page_number": page_num + 1,

                        "chunk_index": chunk_index,

                        "image_paths": ",".join(
                            saved_images
                        ) if saved_images else ""

                    }
                }

                all_chunks.append(chunk_data)

    finally:

        doc.close()

    print(
        f"Finished parsing {file_id}: "
        f"{len(all_chunks)} chunks"
    )

    return all_chunks