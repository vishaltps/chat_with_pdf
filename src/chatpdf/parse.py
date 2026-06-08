from pypdf import PdfReader

def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
  """Return [(page_number, page_text), ...], page_number starting at 1.
  Raise ValueError if the PDF yields no extractable text (e.g. it's a scan)."""
  reader = PdfReader(pdf_path)
  data = enumerate(reader.pages, start=1)
  results = []
  for number, page in data:
    text = page.extract_text()
    results.append((number, text))

  all_empty = not any(s.strip() for _, s in results)
  if all_empty:
    raise ValueError("No extractable text found in the PDF")
  return results

if __name__ == "__main__":
  import sys
  for number, text in extract_pages(sys.argv[1]):
    print(f"--- Page {number} ---\n{text[:200]}\n")
