import argparse
import sys

from .chunking import load_folder
from .evaluate import evaluate, load_questions
from .rag import answer
from .retrieval import Retriever


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragkit", description="Ask questions about a folder of .md/.txt notes.")
    p.add_argument("--docs", default="data/docs", help="folder with your notes (default: data/docs)")
    p.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="answer one question from the notes")
    ask.add_argument("question")
    ask.add_argument("--llm", action="store_true", help="use the Anthropic API (needs ANTHROPIC_API_KEY)")
    ask.add_argument("--show-context", action="store_true", help="also print the retrieved passages and scores")
    ev = sub.add_parser("eval", help="measure retrieval quality on a question set")
    ev.add_argument("--questions", default="data/questions.json")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        chunks = load_folder(args.docs)
        if not chunks:
            raise ValueError(f"no .md or .txt notes found in {args.docs}")
        if args.cmd == "ask":
            return ask(args, chunks)
        questions = load_questions(args.questions)
        print(f"{len(chunks)} chunks, {len(questions)} questions\n")
        print(f"{'mode':8} {'hit@1':>6} {'hit@3':>6} {'MRR':>6}")
        for mode in ("bm25", "vector", "hybrid"):
            r = evaluate(Retriever(chunks, mode), questions)
            print(f"{mode:8} {r['hit@1']:6.2f} {r['hit@3']:6.2f} {r['mrr']:6.2f}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def ask(args, chunks) -> int:
    llm = None
    if args.llm:
        try:
            from .rag import AnthropicLLM

            llm = AnthropicLLM()
        except ImportError:
            print("error: --llm needs the anthropic package: pip install anthropic", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001 - the SDK raises its own error types (for example a missing key)
            print(f"error: could not set up the LLM: {exc}", file=sys.stderr)
            return 1
    retriever = Retriever(chunks, args.mode)
    a = answer(args.question, retriever, llm)
    print(a.text)
    if a.sources:
        print("\nSources:", ", ".join(a.sources))
    if args.show_context:
        print("\nRetrieved passages:")
        for chunk, score in retriever.search(args.question, 4):
            print(f"  {chunk.source} #{chunk.index}  score {score:.3f}  {chunk.text[:90]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
