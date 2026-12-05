"""lupa-index: headless catalog indexer (see docs/INDEXER.md).

  python lupa_index.py scan    --config indexer.toml [--publish] [--full] [--dry-run] [--retry-errors]
                                                     [--allow-mass-removal]
  python lupa_index.py publish --config indexer.toml
  python lupa_index.py restore --config indexer.toml   (rebuild a lost working catalog from the share)
  python lupa_index.py verify  --config indexer.toml
  python lupa_index.py search  --config indexer.toml "red truck in snow" [-n 20]

Exit codes: 0 ok | 1 unexpected failure | 2 usage, config or model provisioning error | 3 another run holds the lock
| 4 finished, but a root was unavailable/partially scanned or a mass removal was refused (scan --publish then keeps
the previous generation) | 5 verify found problems | 6 publishing failed (the previous generation stays current).
"""
import argparse
import json
import logging
import os
import sys
from logging.handlers import RotatingFileHandler

import client
import config
import derive
import embedding
import faces
import indexer
import publish
from catalog import Catalog, CatalogError

log = logging.getLogger("lupa.index")
EXIT_OK, EXIT_FAILURE, EXIT_USAGE, EXIT_LOCKED, EXIT_PARTIAL, EXIT_INVALID, EXIT_PUBLISH = 0, 1, 2, 3, 4, 5, 6
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"


class ProvisioningError(RuntimeError):
    pass


def _session(cfg: config.Config, filename: str):
    import onnxruntime as ort          # only scan/search need inference
    path = cfg.models_dir / filename
    if not path.is_file():
        raise ProvisioningError(f"missing {path} (see README: tools/export_siglip_onnx.py)")
    providers = embedding.providers(cfg.providers)
    session = ort.InferenceSession(str(path), providers=providers)
    if session.get_providers()[0] != providers[0]:
        log.warning("%s runs on %s, not %s", filename, session.get_providers()[0], providers[0])
    return session


def _derivers(cfg: config.Config):
    """The optional face model and OCR engine the config asks for; a missing one is a provisioning error."""
    face_model = ocr_engine = None
    if cfg.faces:
        try:
            face_model = faces.FaceModel(cfg.models_dir)
        except (FileNotFoundError, ImportError) as e:
            raise ProvisioningError(f"{e} (or set [index] faces = false)") from e
    if cfg.ocr:
        try:
            ocr_engine = derive.Ocr()
        except ImportError as e:
            raise ProvisioningError(f"text recognition needs rapidocr_onnxruntime (docs/INDEXER.md): {e}") from e
    return face_model, ocr_engine


def cmd_scan(cfg, args) -> int:
    opts = indexer.Options(full=args.full, dry_run=args.dry_run, retry_errors=args.retry_errors,
                           allow_mass_removal=args.allow_mass_removal)
    catalog_dir = cfg.work_dir / "catalog"
    if opts.dry_run:                   # read-only: no lock, no model, no catalog creation
        catalog = Catalog(catalog_dir, readonly=True) if (catalog_dir / "catalog.json").exists() else None
        summary = indexer.scan(cfg, catalog, None, opts)
    else:
        with indexer.exclusive_lock(cfg.work_dir / "indexer.lock"):
            session = _session(cfg, embedding.IMAGE_ENCODER)
            log.info("image encoder on %s", session.get_providers()[0])
            face_model, ocr_engine = _derivers(cfg)
            catalog = Catalog(catalog_dir, create=True)
            summary = indexer.scan(cfg, catalog, session, opts, face_model, ocr_engine)
            partial = any(r["status"] != "ok" for r in summary["roots"].values())
            if args.publish and partial:
                log.warning("not publishing: a root was not fully scanned; the previous generation stays current")
            elif args.publish:
                summary["publish"] = _publish(cfg, catalog)
        logs = cfg.work_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / f"scan-{summary['run_id']}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if summary.get("publish", {}).get("error"):
        return EXIT_PUBLISH
    return EXIT_PARTIAL if any(r["status"] != "ok" for r in summary["roots"].values()) else EXIT_OK


def _publish(cfg, catalog) -> dict:
    try:
        return publish.publish(cfg, catalog)
    except (publish.PublishError, CatalogError, OSError) as e:
        log.error("publish failed, previous generation stays current: %s", e)
        return {"error": f"{type(e).__name__}: {e}"}


def cmd_publish(cfg, args) -> int:
    with indexer.exclusive_lock(cfg.work_dir / "indexer.lock"):
        result = _publish(cfg, Catalog(cfg.work_dir / "catalog"))
    print(json.dumps(result, indent=1))
    return EXIT_PUBLISH if "error" in result else EXIT_OK


def cmd_restore(cfg, args) -> int:
    with indexer.exclusive_lock(cfg.work_dir / "indexer.lock"):
        print(json.dumps(indexer.restore(cfg), indent=1))
    return EXIT_OK


def cmd_verify(cfg, args) -> int:
    problems, stats = Catalog(cfg.work_dir / "catalog", readonly=True).verify({root.id for root in cfg.roots})
    print(json.dumps({"ok": not problems, "problems": problems, **stats}, indent=1))
    return EXIT_INVALID if problems else EXIT_OK


def cmd_search(cfg, args) -> int:
    catalog = Catalog(cfg.work_dir / "catalog", readonly=True)
    files = {name: cfg.models_dir / name for name in embedding.TEXT_FILES}
    vector = embedding.load_text_encoder(files)([args.query])[0]
    roots = {root.id: root.path for root in cfg.roots}
    for row in catalog.search(vector, args.n):
        where = roots[row["root_id"]] / row["rel_path"] if row["root_id"] in roots else f"{row['root_id']}:{row['rel_path']}"
        print(f"{row['score']:.3f}  {row['taken_at']:<25}  {where}")
    return EXIT_OK


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="lupa-index", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("scan", "publish", "restore", "verify", "search"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        if name == "scan":
            p.add_argument("--publish", action="store_true", help="publish afterwards if every root scanned fully")
            p.add_argument("--full", action="store_true", help="re-read, re-hash and re-embed every file")
            p.add_argument("--dry-run", action="store_true", help="enumerate and report the plan; change nothing")
            p.add_argument("--retry-errors", action="store_true", help="retry files that failed too often")
            p.add_argument("--allow-mass-removal", action="store_true", help="permit removing a large share of a root")
        if name == "search":
            p.add_argument("query")
            p.add_argument("-n", type=int, default=20)
    if sys.stdout is None:             # lupa-indexw.exe (no console, for the scheduler): the log file is the output
        sys.stdout = sys.stderr = open(os.devnull, "w")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format=LOG_FORMAT)
    handler = None
    try:
        cfg = config.load(args.config)
        if args.command in ("scan", "publish", "restore") and not getattr(args, "dry_run", False):
            (cfg.work_dir / "logs").mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(cfg.work_dir / "logs" / "indexer.log", maxBytes=5_000_000, backupCount=3,
                                          encoding="utf-8")
            handler.setFormatter(logging.Formatter(LOG_FORMAT))
            logging.getLogger().addHandler(handler)
        return {"scan": cmd_scan, "publish": cmd_publish, "restore": cmd_restore, "verify": cmd_verify,
                "search": cmd_search}[args.command](cfg, args)
    except (config.ConfigError, ProvisioningError) as e:
        log.error("%s", e)
        return EXIT_USAGE
    except indexer.Locked as e:
        log.error("%s", e)
        return EXIT_LOCKED
    except (CatalogError, client.ClientError) as e:
        log.error("%s", e)
        return EXIT_FAILURE
    except Exception:
        log.exception("indexer failed")
        return EXIT_FAILURE
    finally:
        if handler:
            logging.getLogger().removeHandler(handler)
            handler.close()

if __name__ == "__main__":
    sys.exit(main())
