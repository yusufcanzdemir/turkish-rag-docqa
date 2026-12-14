"""Pack the processed data and vector index of configs into a zip for another machine.

Building the index is the slow step without an NVIDIA GPU (E5-large on a 12-core CPU:
~1.4 chunks/s, about 2.5 hours for the 12,063 ÖSYM chunks). The bundle holds what the configs
need at run time, so the receiving machine only unzips it in the project root:

- ``<processed_dir>/pages/*.jsonl`` (extracted text) and the config's chunks file,
- a Chroma database with only the configs' collections (vectors copied, not recomputed; the
  local index folder also holds the collections of earlier experiments).

The source PDFs are not included (the UI still needs them to show cited pages).

Usage:
    python scripts/export_bundle.py --config configs/final_struct_rerank.yaml --out bundle.zip
"""

import argparse
import json
import logging
import shutil
import subprocess
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from rag_assistant.pipeline import (
    DEFAULT_CONFIG,
    PipelineConfig,
    index_signature,
    load_chunks,
    open_index,
)
from rag_assistant.utils.logging import setup_logging
from rag_assistant.vectorstore.chroma_store import ChromaStore

logger = logging.getLogger("export_bundle")


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def copy_index(config: PipelineConfig, target_root: Path) -> int:
    """Copy the config's collection into a Chroma database under ``target_root``.

    The copy keeps the collection name, the index signature, the HNSW setting and the order
    of the chunks file. Returns the number of vectors copied.
    """
    source = open_index(config)  # raises if missing or built with other settings
    chunks = load_chunks(config.chunks_path)
    embeddings = source.get_embeddings([c.chunk_id for c in chunks])
    store_cfg = config["vectorstore"]
    target = ChromaStore(
        target_root / store_cfg["path"],
        collection=config.index_name,
        hnsw_ef_search=store_cfg.get("hnsw_ef_search", 100),
    )
    target.reset(metadata=index_signature(config))
    target.add(chunks, embeddings)
    count = target.count()
    target.client.close()  # flush to disk before the files are zipped
    return count


def main() -> None:
    """Build the bundle zip."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", type=Path, help="repeatable")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    setup_logging()

    configs = [PipelineConfig(p) for p in (args.config or [Path(DEFAULT_CONFIG)])]
    if len({c["vectorstore"]["path"] for c in configs}) != 1:
        raise SystemExit("All configs must use the same vectorstore.path")
    manifest = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "configs": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        files: set[Path] = set()
        for config in configs:
            count = copy_index(config, staging)
            files.update(sorted(config.pages_dir.glob("*.jsonl")))
            files.add(config.chunks_path)
            manifest["configs"].append(
                {
                    "config": config.path.as_posix(),
                    "collection": config.index_name,
                    "chunks_file": config.chunks_path.as_posix(),
                    "vectors": count,
                }
            )
            logger.info("%s: %d vectors in %s", config.name, count, config.index_name)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(files):
                bundle.write(path, path.as_posix())
            index_root = staging / configs[0]["vectorstore"]["path"]
            for path in sorted(index_root.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(staging).as_posix())
            bundle.writestr("BUNDLE.json", json.dumps(manifest, indent=2) + "\n")
        shutil.rmtree(staging / configs[0]["vectorstore"]["path"], ignore_errors=True)
    size_mb = args.out.stat().st_size / 1e6
    logger.info("Bundle -> %s (%.0f MB). Unzip it in the project root.", args.out, size_mb)


if __name__ == "__main__":
    main()
