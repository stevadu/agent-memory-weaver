from __future__ import annotations

import argparse
import json

from .store import add_item, load_store, save_store, search


def _cmd_add(args: argparse.Namespace) -> None:
    store = load_store(args.store)
    tags = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else []
    result = add_item(
        store,
        item_id=args.id,
        text=args.text,
        tags=tags,
        image_caption=args.image_caption,
        salience=args.salience,
    )
    save_store(store, args.store)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _cmd_search(args: argparse.Namespace) -> None:
    store = load_store(args.store)
    result = search(store, query=args.query, top_k=args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="agent-memory-weaver CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="add memory item")
    p_add.add_argument("--store", required=True)
    p_add.add_argument("--id", required=True)
    p_add.add_argument("--text", required=True)
    p_add.add_argument("--tags", default="")
    p_add.add_argument("--image-caption", default="")
    p_add.add_argument("--salience", type=float, default=0.5)
    p_add.set_defaults(func=_cmd_add)

    p_search = sub.add_parser("search", help="search memory store")
    p_search.add_argument("--store", required=True)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.set_defaults(func=_cmd_search)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
