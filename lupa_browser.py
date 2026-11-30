"""lupa-browser: read-only client of the published catalog (docs/PUBLISHING.md). The desktop GUI comes next; for now:

  python lupa_browser.py status [--publish-dir DIR] [--config browser.toml] [--cache-dir DIR]
  python lupa_browser.py search "red truck in snow" [-n 20] [same options]

The catalog is found via --publish-dir, else publish_dir in the config (--config or the per-user browser.toml),
else by walking up from this program's own location (when launched from the share).
Exit codes: 0 ok | 1 failure | 2 usage/config error | 3 served from the local cache because the share is unavailable.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import client
import embedding

log = logging.getLogger("lupa.client")
EXIT_OK, EXIT_FAILURE, EXIT_CACHED = 0, 1, 3      # 2 = usage error, from argparse


def open_generation(args) -> client.Generation:
    settings = client.load_settings(Path(args.config) if args.config else None)
    publish_dir = (Path(args.publish_dir) if args.publish_dir else settings.publish_dir
                   or client.find_publish_dir(Path(sys.argv[0]).resolve().parent))
    cache_dir = Path(args.cache_dir) if args.cache_dir else settings.cache_dir
    return client.open_catalog(publish_dir, cache_dir, settings.roots)


def cmd_status(gen: client.Generation, args) -> int:
    roots = {root_id: {"path": path, "reachable": Path(path).is_dir()} for root_id, path in gen.roots.items()}
    print(json.dumps({"generation": gen.id, "published_at": gen.manifest["created_at"], "cached_only": gen.cached_only,
                      "problem": gen.problem, "assets": gen.manifest["counts"]["assets"], "cache": str(gen.path),
                      "roots": roots}, indent=1))
    return EXIT_CACHED if gen.cached_only else EXIT_OK


def cmd_search(gen: client.Generation, args) -> int:
    import onnxruntime as ort
    session = ort.InferenceSession(str(gen.models[embedding.TEXT_ENCODER]), providers=ort.get_available_providers())
    tokenizer = embedding.load_tokenizer(gen.models[embedding.TOKENIZER])
    vector = embedding.encode_texts(session, tokenizer, [args.query])[0]
    for row in gen.catalog.search(vector, args.n):
        path = gen.resolve(row["root_id"], row["rel_path"])
        print(f"{row['score']:.3f}  {row['taken_at']:<25}  {path}{'' if path.exists() else '  [offline]'}")
    return EXIT_CACHED if gen.cached_only else EXIT_OK


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="lupa-browser", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "search"):
        p = sub.add_parser(name)
        p.add_argument("--publish-dir")
        p.add_argument("--config")
        p.add_argument("--cache-dir")
        if name == "search":
            p.add_argument("query")
            p.add_argument("-n", type=int, default=20)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(message)s")
    try:
        gen = open_generation(args)
        return {"status": cmd_status, "search": cmd_search}[args.command](gen, args)
    except client.ClientError as e:
        log.error("%s", e)
        return EXIT_FAILURE
    except Exception:
        log.exception("lupa-browser failed")
        return EXIT_FAILURE


if __name__ == "__main__":
    sys.exit(main())
