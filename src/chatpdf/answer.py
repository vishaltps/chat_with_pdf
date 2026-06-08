import anthropic
from chatpdf.retrieve import retrieve
from chatpdf.prompt import build_prompt
from chatpdf.config import CHAT_MODEL, TOP_K, RELEVANCE_MAX_DISTANCE

_client = None
def _get_client() -> anthropic.Anthropic:
  global _client
  if _client is None:
      _client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY
  return _client

def answer_question(question: str) -> str:
  chunks = retrieve(question, top_k=TOP_K)

  if not chunks or chunks[0].distance > RELEVANCE_MAX_DISTANCE:
    return "I couldn't find this in the document."

  prompt = build_prompt(question, chunks)

  response = _get_client().messages.create(
      model=CHAT_MODEL,
      max_tokens=1024,
      system=prompt["system"],
      messages=prompt["messages"],
  )

  return next(b.text for b in response.content if b.type == "text")