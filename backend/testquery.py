import asyncio
import traceback

from services.rag_engine import RAGEngine


async def test():

    print("Creating RAG engine...")

    rag = RAGEngine()

    print("Starting query_stream...")

    try:

        async for chunk in rag.query_stream(
            "What is the problem statement of RICA - THE EDU-ROBOT?"
        ):

            print("\nCHUNK TYPE:", type(chunk))
            print("CHUNK:", repr(chunk))

    except Exception as e:

        print("\n========== ERROR ==========")
        print("ERROR TYPE:", type(e).__name__)
        print("ERROR:", str(e))

        traceback.print_exc()


asyncio.run(test())