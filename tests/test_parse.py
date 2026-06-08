
from pathlib import Path
from chatpdf.parse import extract_pages

SAMPLE = str(Path(__file__).parent / "fixtures" / "sample.pdf")
KNOWN_WORD = "PDF"


def test_returns_nonempty_list():
  pages = extract_pages(SAMPLE)
  assert isinstance(pages, list)
  assert len(pages) > 0

def test_page_numbers_starts_at_one():
  pages = extract_pages(SAMPLE)
  numbers = [num for num , _text in pages]
  assert numbers[0] == 1

def test_page_one_contains_known_word():
  pages = extract_pages(SAMPLE)
  first_page = pages[0][1]
  assert KNOWN_WORD.lower() in first_page.lower()