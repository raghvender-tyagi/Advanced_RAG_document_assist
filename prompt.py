def build_prompt(context, query):
    return f"""
You are a factual assistant.
Answer ONLY using the provided context.

Context:
{context}

Question:
{query}

If the answer is not present, say:
"Not found in the documents."
"""
