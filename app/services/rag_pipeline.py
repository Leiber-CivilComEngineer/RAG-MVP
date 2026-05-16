import os
import time
import dashscope

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set DashScope API key
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")


def retrieve_documents(vector_store, query):

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    docs = retriever.invoke(query)

    return docs


def stream_answer(vector_store, query):

    # 1. Retrieve related chunks
    docs = retrieve_documents(
        vector_store,
        query
    )

    print("\n========== RETRIEVED CHUNKS ==========\n")

    for i, doc in enumerate(docs, start=1):

        print(f"Chunk {i}")
        print(doc.page_content[:300])
        print("------")

    # 2. Build context
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # 3. Build prompt
    prompt = f"""
Answer the question based ONLY on the context below.

Context:
{context}

Question:
{query}
"""

    print("\n========== PROMPT ==========\n")
    print(prompt[:1000])

    # 4. Call Qwen streaming API
    responses = dashscope.Generation.call(
        model="qwen-turbo",
        prompt=prompt,
        stream=True,
        incremental_output=True
    )

    print("\n========== STREAMING START ==========\n")

    # 5. Stream tokens
    for response in responses:

        print("\nNEW RESPONSE RECEIVED")

        # Print full raw response
        print(response)

        if response.status_code == 200:

            text = response.output.text

            # Debug streaming behavior
            print("TOKEN:", repr(text))
            print("TIME:", time.time())

            # Artificial delay for debugging
            time.sleep(0.5)

            yield text

        else:

            print("ERROR RESPONSE")
            print(response)