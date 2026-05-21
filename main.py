"""main.py — CLI entry point for the word-tagging pipeline."""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orchestration.word_tagging_agent.word_tagging_agent import load_data, word_tagging_agent


def _resolve_path(filepath: str) -> str:
    path = Path(filepath).expanduser()
    if path.is_absolute() or path.exists():
        return str(path)
    local_path = AGENT_DIR / path
    if local_path.exists():
        return str(local_path)
    return str(REPO_ROOT / path)


def _load_preview(filepath: str) -> tuple[int, int, dict]:
    actions, features, extra = load_data(filepath)
    return len(actions), len(features), extra


def _format_result(result: dict) -> str:
    """Pretty-print summary block; word_tags one token per line."""
    word_tags = result.get("word_tags", {})
    rest = {k: v for k, v in result.items() if k != "word_tags"}

    lines = []
    summary_json = json.dumps(rest, indent=2)
    lines.append(summary_json[:-1].rstrip())

    lines.append('  "word_tags": {')
    items = list(word_tags.items())
    for i, (token, tags) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        tag_str = json.dumps(tags, separators=(", ", ": "))
        lines.append(f'    {json.dumps(token)}: {tag_str}{comma}')
    lines.append("  }")
    lines.append("}")

    return "\n".join(lines)


def main() -> None:
    input_filepath = _resolve_path(input("Enter JSON or Excel (.xlsx) file path: ").strip())
    try:
        n_actions, n_features, extra = _load_preview(input_filepath)
        extra_summary = ", ".join(f"{len(v)} {k}" for k, v in extra.items())
        print(f"\nLoaded {n_actions} actions, {n_features} features" + (f", {extra_summary}" if extra_summary else "") + "\n")
    except Exception as exc:
        print(f"Error loading file: {exc}")
        sys.exit(1)

    project_name = os.getenv("PROJECT_NAME") or os.getenv("project_name")
    user_id_pattern = None
    print("Ask questions. Type 'exit' to quit.\n")
    while True:
        user_query = input("Query: ").strip()
        if user_query.lower() in ("exit", "quit"):
            break
        if not user_query:
            continue
        result = word_tagging_agent(
            user_query,
            input_filepath,
            user_id_pattern=user_id_pattern,
            project_name=project_name,
            config_path=str(AGENT_DIR / "wordtagging_thresholds.json"),
            feature_aliases_path=str(AGENT_DIR / "feature_aliases.json"),
            feature_action_path=str(AGENT_DIR / "feature_action.json"),
        )
        print("\n" + _format_result(result))


if __name__ == "__main__":
    main()
