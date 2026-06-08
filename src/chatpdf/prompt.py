from chatpdf.retrieve import RetrievedChunk

# The grounding contract: answer only from the supplied context, cite the page,
# and decline with a fixed phrase when the answer isn't there.
SYSTEM_PROMPT = """You are a precise assistant that answers questions about a single PDF document.

Rules:
- Answer ONLY using the numbered context passages in the user's message. Do not use any outside knowledge.
- For every claim, cite the page it came from in the form (p. N), using the page number labelled on that passage.
- If the answer is not contained in the context, reply exactly: "I couldn't find this in the document." and nothing else.
- Be concise and stay faithful to the context."""


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> dict:
    """Build the system + user messages for Anthropic's messages.create(). The
    user turn is the numbered, page-labelled context followed by the question."""
    blocks = [
        f"[{i}] (page {chunk.page_number})\n{chunk.content}"
        for i, chunk in enumerate(chunks, start=1)
    ]
    context = "\n\n".join(blocks)
    user_content = f"Context passages:\n\n{context}\n\nQuestion: {question}"

    return {
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_content}],
    }
