# answer_question wires retrieve -> build_prompt -> Claude. Both the DB and the
# LLM are stubbed, so these tests are fast, offline, and free. They pin the two
# behaviours that matter: (a) it calls the LLM with grounded context when chunks
# are relevant, and (b) it does NOT call the LLM when nothing is relevant enough.
from unittest.mock import patch, MagicMock
from chatpdf.answer import answer_question
from chatpdf.retrieve import RetrievedChunk
from chatpdf.config import RELEVANCE_MAX_DISTANCE


def _chunk(distance, content="Photosynthesis converts sunlight into energy.", page=3):
  return RetrievedChunk(content=content, page_number=page, distance=distance)


def _fake_message(text):
  """Mimic anthropic's response: .content is a list of blocks; a text block has
  .type == 'text' and .text."""
  block = MagicMock()
  block.type = "text"
  block.text = text
  response = MagicMock()
  response.content = [block]
  return response


@patch("chatpdf.answer._get_client")
@patch("chatpdf.answer.retrieve")
def test_calls_llm_and_returns_text_when_relevant(mock_retrieve, mock_get_client):
  mock_retrieve.return_value = [_chunk(RELEVANCE_MAX_DISTANCE - 0.1)]  # comfortably relevant
  client = mock_get_client.return_value
  client.messages.create.return_value = _fake_message("Photosynthesis turns light into energy (p.3).")

  answer = answer_question("How does photosynthesis work?")

  assert client.messages.create.called
  assert "Photosynthesis" in answer


@patch("chatpdf.answer._get_client")
@patch("chatpdf.answer.retrieve")
def test_does_not_call_llm_when_best_chunk_too_far(mock_retrieve, mock_get_client):
  mock_retrieve.return_value = [_chunk(RELEVANCE_MAX_DISTANCE + 0.1)]  # too far to trust
  client = mock_get_client.return_value

  answer = answer_question("Something unrelated to the PDF")

  client.messages.create.assert_not_called()  # the "I don't know" path skips the LLM entirely
  assert answer  # still returns a (non-empty) message to the user


@patch("chatpdf.answer._get_client")
@patch("chatpdf.answer.retrieve")
def test_does_not_call_llm_when_no_chunks(mock_retrieve, mock_get_client):
  mock_retrieve.return_value = []
  client = mock_get_client.return_value

  answer = answer_question("Anything at all")

  client.messages.create.assert_not_called()
  assert answer
