# build_prompt is pure — no network, no DB. It turns a question + retrieved
# chunks into the arguments for an Anthropic messages.create() call.
from chatpdf.prompt import build_prompt
from chatpdf.retrieve import RetrievedChunk


def _chunks():
  return [
    RetrievedChunk(content="Photosynthesis converts sunlight into energy.", page_number=3, distance=0.2),
    RetrievedChunk(content="Tax law governs personal income.", page_number=7, distance=0.4),
  ]


def test_returns_system_and_user_message():
  prompt = build_prompt("How does photosynthesis work?", _chunks())

  # Anthropic shape: system is a TOP-LEVEL string, messages are user/assistant only.
  assert isinstance(prompt["system"], str)
  assert prompt["messages"][0]["role"] == "user"
  assert all(m["role"] != "system" for m in prompt["messages"])


def test_system_message_enforces_grounding_and_citations():
  prompt = build_prompt("How does photosynthesis work?", _chunks())
  system = prompt["system"].lower()

  # Must tell the model to answer only from context, and to cite pages.
  assert "context" in system
  assert "page" in system or "cite" in system
  # And to say it doesn't know when the answer isn't in the context.
  assert "don't know" in system or "do not know" in system or "couldn't find" in system


def test_user_message_contains_every_page_number_and_the_question():
  question = "How does photosynthesis work?"
  prompt = build_prompt(question, _chunks())
  user = prompt["messages"][0]["content"]

  assert question in user
  assert "3" in user   # page numbers must be present so the model can cite them
  assert "7" in user
  # The chunk text should be in there too.
  assert "Photosynthesis converts sunlight" in user
