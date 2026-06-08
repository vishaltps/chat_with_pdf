import argparse

from chatpdf.config import TOP_K
from chatpdf.db import get_connection
from chatpdf.ingest import ingest_pdf
from chatpdf.retrieve import retrieve
from chatpdf.answer import answer_question


def ingest_command(pdf_path: str) -> None:
    doc_id = ingest_pdf(pdf_path)
    with get_connection() as conn:
        chunk_count = conn.execute(
            "SELECT count(*) FROM chunks WHERE document_id = %s", (doc_id,)
        ).fetchone()[0]
    print(f"Ingested {pdf_path}: {chunk_count} chunks (document id {doc_id})")


def search_command(question: str, top_k: int, explain: bool = False) -> None:
    results = retrieve(question, top_k=top_k)
    if not results:
        print("No matching chunks found.")
        return
    for c in results:
        snippet = c.content[:150].replace("\n", " ").strip()
        print(f"[p.{c.page_number}  dist {c.distance:.3f}]  {snippet}…")

def ask_command(question: str) -> None:
    print(answer_question(question))


def chat_command() -> None:
    print("Chat with your PDF. Type a question, or 'exit' to quit.\n")
    while True:
        try:
            question = input("you › ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl-D / Ctrl-C exits cleanly
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        # Each question is answered independently — no conversation memory.
        print(f"pdf › {answer_question(question)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(prog="chatpdf", description="Chat with a PDF (RAG).")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Parse, chunk, embed and store a PDF.")
    ingest_parser.add_argument("pdf_path", help="Path to the PDF file.")

    search_parser = subparsers.add_parser("search", help="Retrieve the most relevant chunks for a question.")
    search_parser.add_argument("question", help="The question to search for.")
    search_parser.add_argument(
        "-k", "--top-k", type=int, default=TOP_K,
        help=f"How many chunks to return (default {TOP_K}).",
    )

    ask_parser = subparsers.add_parser("ask", help="Answer a question from the PDF, with page citations.")
    ask_parser.add_argument("question", help="The question to answer.")

    subparsers.add_parser("chat", help="Interactive Q&A loop (type 'exit' to quit).")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_command(args.pdf_path)
    elif args.command == "search":
        search_command(args.question, args.top_k)
    elif args.command == "ask":
        ask_command(args.question)
    elif args.command == "chat":
        chat_command()


if __name__ == "__main__":
    main()
