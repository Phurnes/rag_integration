import os

from services.pdf_parser import parse_pdf
from services.rag_engine import RAGEngine


BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "uploads"
)


def main():

    print("\n================================")
    print("LOCAL PDF RAG")
    print("================================")

    # -----------------------------------------
    # Create RAG engine
    # -----------------------------------------

    rag = RAGEngine()

    # -----------------------------------------
    # Find PDFs
    # -----------------------------------------

    pdf_files = [

        os.path.join(
            UPLOAD_DIR,
            file
        )

        for file in os.listdir(
            UPLOAD_DIR
        )

        if file.lower().endswith(".pdf")

    ]

    if not pdf_files:

        print(
            "\nNo PDF files found in:"
        )

        print(UPLOAD_DIR)

        return

    # -----------------------------------------
    # Process PDFs
    # -----------------------------------------

    for pdf_path in pdf_files:

        print("\n================================")
        print(
            "Processing:",
            os.path.basename(pdf_path)
        )
        print("================================")

        chunks = parse_pdf(
            pdf_path
        )

        rag.add_documents(
            chunks
        )

    # -----------------------------------------
    # Interactive question loop
    # -----------------------------------------

    print("\n================================")
    print("RAG READY")
    print("Type your question.")
    print("Type 'exit' to stop.")
    print("================================\n")

    while True:

        question = input(
            "\nYou: "
        ).strip()

        if question.lower() in {
            "exit",
            "quit"
        }:

            print("Goodbye.")

            break

        if not question:

            continue

        try:

            result = rag.generate_answer(
                question
            )

            print("\n--------------------------------")
            print("ANSWER")
            print("--------------------------------")

            print(
                result["answer"]
            )

            print("\n--------------------------------")
            print("SOURCES")
            print("--------------------------------")

            for source in result["sources"]:

                print(
                    f"- "
                    f"{source['file_id']} "
                    f"(Page "
                    f"{source['page_number']})"
                )

        except Exception as e:

            print("\nERROR:")
            print(e)


if __name__ == "__main__":

    main()