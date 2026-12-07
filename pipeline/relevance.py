from google import genai
from google.genai import types

# 30 s timeout (milliseconds) so a hung API call can't freeze the worker.
_gemini_client = genai.Client(http_options=types.HttpOptions(timeout=30_000))

RELEVANCE_SYSTEM_INSTRUCTION = (
    "You judge whether retrieved document excerpts contain enough "
    "information to answer a question. Respond with exactly one word: "
    "'yes' if the excerpts are sufficient, 'no' if they are not."
)


def is_relevant(question: str, context_chunks: list) -> bool:
    """Cheap yes/no LLM check — not a full answer, just a judgment.

    Fails OPEN: if the check errors out or returns nothing, assume the
    context is relevant so the pipeline continues to answer generation
    instead of crashing the request.
    """
    context_block = "\n\n".join(
        f"[Page {chunk['page']}]: {chunk['text']}" for chunk in context_chunks
    )
    prompt = f"Question: {question}\n\nRetrieved excerpts:\n{context_block}"

    config = types.GenerateContentConfig(
        system_instruction=RELEVANCE_SYSTEM_INSTRUCTION,
        temperature=0.0,            
        max_output_tokens=256,
        thinking_config=types.ThinkingConfig(thinking_level="low"),
    )

    try:
        response = _gemini_client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
            config=config,
        )
        text = response.text  # can be None (token limit, safety block, empty reply)
    except Exception:
        text = None

    if not text:
        return True  
    return text.strip().lower().startswith("yes")