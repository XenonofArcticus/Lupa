"""lupa-browser: read-only client of the published catalog (docs/BROWSER.md, docs/PUBLISHING.md).

  python lupa_browser.py [gui] [--publish-dir DIR] [--config browser.toml] [--cache-dir DIR]   the desktop app
  python lupa_browser.py status [same options]
  python lupa_browser.py search "red truck in snow" [-n 20] [--html results.html] [same options]
  python lupa_browser.py search [...]          no query: interactive, the model loads once (blank line quits)

The catalog is found via --publish-dir, else publish_dir in the config (--config or the per-user browser.toml),
else by walking up from this program's own location (when launched from the share).
Exit codes: 0 ok | 1 failure | 2 usage/config error | 3 served from the local cache because the share is unavailable.
"""
import argparse
import base64
import html
import json
import logging
import logging.handlers
import os
import sys
import webbrowser
from pathlib import Path


def _run_local_copy():
    """Lupa.exe started from a network share: start a per-user local copy of this build instead, made on its first
    start (a cache, like the query model). Loading the program's 640 MB over SMB costs about 8 s on every start, and
    a copy running from the share would keep its files there locked against updates."""
    exe = Path(sys.executable)
    if (not getattr(sys, "frozen", False) or os.name != "nt" or "LUPA_LAUNCHED_FROM" in os.environ
            or sys.argv[1:2] in (["status"], ["search"])):       # command-line use: keep the exit code and output
        return
    import ctypes
    import shutil
    import subprocess
    drive = os.path.splitdrive(str(exe))[0]
    if not (drive.startswith("\\\\") or ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4):   # 4: remote
        return
    st = exe.stat()
    builds = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Lupa" / "app"
    local = builds / f"{st.st_size}-{st.st_mtime_ns}"
    try:
        if not (local / exe.name).is_file():
            tmp = builds / f".{local.name}.{os.getpid()}.tmp"
            shutil.copytree(exe.parent, tmp)
            try:
                os.replace(tmp, local)
            except OSError:                  # a simultaneous first start got there first
                shutil.rmtree(tmp, ignore_errors=True)
            for old in builds.iterdir():     # earlier builds: a running one cannot be renamed and stays for now
                if old != local and not old.name.startswith("."):
                    try:
                        os.rename(old, builds / f".{old.name}.old")
                        shutil.rmtree(builds / f".{old.name}.old", ignore_errors=True)
                    except OSError:
                        pass
        subprocess.Popen([str(local / exe.name), *sys.argv[1:]], env={**os.environ, "LUPA_LAUNCHED_FROM": str(exe.parent)})
    except OSError:
        return                               # e.g. no space on the local disk: run from the share after all
    sys.exit(0)


if __name__ == "__main__":
    _run_local_copy()

import client  # noqa: E402  (after the relaunch: these load the large native libraries)
import embedding  # noqa: E402

log = logging.getLogger("lupa.client")
EXIT_OK, EXIT_FAILURE, EXIT_CACHED = 0, 1, 3      # 2 = usage error, from argparse


def locate(args) -> tuple[Path | None, Path | None, dict | None]:
    """(publish_dir, cache_dir, roots) from the options, the settings file, or this program's location."""
    settings = client.load_settings(Path(args.config) if args.config else None)
    publish_dir = (Path(args.publish_dir) if args.publish_dir else settings.publish_dir
                   or client.find_publish_dir(Path(os.environ.get("LUPA_LAUNCHED_FROM") or Path(sys.argv[0]).resolve().parent)))
    return publish_dir, Path(args.cache_dir) if args.cache_dir else settings.cache_dir, settings.roots


def open_generation(args) -> client.Generation:
    return client.open_catalog(*locate(args))


def cmd_status(gen: client.Generation, args) -> int:
    roots = {root_id: {"path": path, "reachable": Path(path).is_dir()} for root_id, path in gen.roots.items()}
    print(json.dumps({"generation": gen.id, "published_at": gen.manifest["created_at"], "cached_only": gen.cached_only,
                      "problem": gen.problem, "assets": gen.manifest["counts"]["assets"], "cache": str(gen.path),
                      "roots": roots}, indent=1))
    return EXIT_CACHED if gen.cached_only else EXIT_OK


def _queries():
    print("Type a query, blank line to quit.", file=sys.stderr)
    while True:
        try:
            query = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not query:
            return
        yield query


def write_html(gen: client.Generation, query: str, rows: list[dict], out: Path):
    """A contact sheet: thumbnails read from the share's packs, each linking to its original."""
    cells = []
    for row in rows:
        thumb = gen.thumbnail(row["thumb"])
        src = f"data:image/webp;base64,{base64.b64encode(thumb).decode()}" if thumb else ""
        original = gen.resolve(row["root_id"], row["rel_path"])
        cells.append(f'<a href="{original.as_uri()}" title="{html.escape(str(original))}"><img src="{src}" alt="">'
                     f'<br>{row["score"]:.3f} {html.escape(row["taken_at"] or "")}<br>{html.escape(row["rel_path"])}</a>')
    out.write_text(f'<!doctype html><meta charset="utf-8"><title>{html.escape(query)}</title><style>body{{font:13px '
                   f'sans-serif;background:#222;color:#ddd}}a{{display:inline-block;width:260px;margin:6px;vertical-align:'
                   f'top;color:inherit;text-decoration:none}}img{{max-width:256px;max-height:256px}}</style>'
                   f'<h3>{html.escape(query)}</h3>{"".join(cells)}', encoding="utf-8")
    webbrowser.open(out.resolve().as_uri())


def cmd_search(gen: client.Generation, args) -> int:
    import onnxruntime as ort
    session = ort.InferenceSession(str(gen.models[embedding.TEXT_ENCODER]), providers=ort.get_available_providers())
    tokenizer = embedding.load_tokenizer(gen.models[embedding.TOKENIZER])
    for query in [args.query] if args.query else _queries():
        rows = gen.catalog.search(embedding.encode_texts(session, tokenizer, [query])[0], args.n)
        for row in rows:
            path = gen.resolve(row["root_id"], row["rel_path"])
            print(f"{row['score']:.3f}  {row['taken_at']:<25}  {path}{'' if path.exists() else '  [offline]'}")
        if args.html:
            write_html(gen, query, rows, Path(args.html))
    return EXIT_CACHED if gen.cached_only else EXIT_OK


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="lupa-browser", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("gui", "status", "search"):
        p = sub.add_parser(name)
        p.add_argument("--publish-dir")
        p.add_argument("--config")
        p.add_argument("--cache-dir")
        if name == "gui":
            p.add_argument("--people-edits", help="folder for naming people (the indexer's people_edits); "
                                                  "default: people_edits in browser.toml, else naming is off")
        if name == "search":
            p.add_argument("query", nargs="?", help="omit for interactive mode")
            p.add_argument("-n", type=int, default=20)
            p.add_argument("--html", help="also write the results as a thumbnail page and open it")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv if argv and not argv[0].startswith("-") or "-h" in argv else ["gui", *argv])
    log_format = "%(asctime)s %(levelname)s %(message)s"
    if sys.stderr is None:             # Lupa.exe has no console: log to the per-user cache folder instead
        log_file = client.default_cache_dir() / "browser.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(level=logging.INFO, format=log_format, handlers=[
            logging.handlers.RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=1, encoding="utf-8")])
        sys.stdout = sys.stderr = open(os.devnull, "w")   # `search` and `status` printing (use --html there)
    else:
        logging.basicConfig(level=logging.INFO, stream=sys.stderr, format=log_format)
    try:
        if args.command == "gui":
            import browser_gui
            settings_path = Path(args.config) if args.config else client.user_settings_path()
            edits = Path(args.people_edits) if args.people_edits else client.load_settings(settings_path).people_edits
            return browser_gui.run(*locate(args), settings_path, edits)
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
