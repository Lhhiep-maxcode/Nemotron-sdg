#!/usr/bin/env python3
"""Export links from saved raw samples to their original query JSONL rows."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from pipeline import exp_paths
from retrieval_sdg.progress import log
from retrieval_sdg.provenance import export_sample_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="default: <experiment>/output/sample_map.jsonl")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    paths = exp_paths(cfg, args.config.resolve().parent)
    enabled = bool(cfg.get("progress", True)) if args.progress is None else args.progress
    try:
        output, count = export_sample_map(paths["exp"], args.output, progress=enabled,
            query_field=cfg.get("query_prep", {}).get("query_field", "query"))
    except (ValueError, OSError) as exc:
        raise SystemExit(f"[mapping] {exc}") from exc
    log(f"[mapping] mapped {count} raw samples -> {output}")


if __name__ == "__main__":
    main()
