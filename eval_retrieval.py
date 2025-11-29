import argparse
import json
from pathlib import Path
from typing import List, Tuple

from rag import build_default_engine


def load_eval_file(path: Path) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            pairs.append((record["query"], record["expected_title"]))
    return pairs


def run_eval(eval_path: Path, top_k: int) -> None:
    engine = build_default_engine()
    examples = load_eval_file(eval_path)

    hits = 0
    for query, expected_title in examples:
        results = engine.retrieve(query, top_k=top_k)
        predicted = results[0]["title"] if results else None
        hit = predicted == expected_title
        hits += int(hit)
        print(f"Q: {query}")
        print(f"Expected: {expected_title} | Predicted: {predicted} | Hit: {hit}")
        print("-" * 60)

    total = len(examples)
    accuracy = hits / total if total else 0.0
    print(f"Accuracy: {accuracy:.2f} ({hits}/{total})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval accuracy against a small JSONL file.")
    parser.add_argument(
        "--eval-file",
        default="tests/retrieval_eval.jsonl",
        help="Path to JSONL with fields: query, expected_title.",
    )
    parser.add_argument("--top-k", type=int, default=1, help="How many chunks to retrieve.")
    args = parser.parse_args()

    eval_path = Path(args.eval_file)
    if not eval_path.exists():
        raise FileNotFoundError(f"Eval file not found: {eval_path}")

    run_eval(eval_path, top_k=args.top_k)


if __name__ == "__main__":
    main()
