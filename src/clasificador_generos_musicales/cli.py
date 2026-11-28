"""Línea de comandos: ``uv run cgm <comando>``.

cgm prepare   # descarga GTZAN y extrae features → data/processed/gtzan_segments.npz
"""

from __future__ import annotations

import argparse
import logging

from . import config, data

DATASET_FILE = config.PROCESSED_DIR / "gtzan_segments.npz"


def cmd_prepare(args: argparse.Namespace) -> None:
    genres_dir = data.find_genres_dir(args.source) if args.source else data.download_gtzan()
    index = data.build_index(genres_dir)
    print(f"{len(index)} pistas encontradas en {genres_dir}")
    ds = data.extract_dataset(index, n_jobs=args.jobs)
    ds.save(DATASET_FILE)
    n_tracks = len(set(ds.track_id))
    print(f"{len(ds.y)} segmentos de {n_tracks} pistas → {DATASET_FILE}")
    print(f"X_feat {ds.X_feat.shape} · X_mel {ds.X_mel.shape}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="cgm", description="Clasificador de géneros musicales")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Descargar GTZAN y extraer features")
    p.add_argument("--source", help="Carpeta local de GTZAN (si no, se descarga de Kaggle)")
    p.add_argument("--jobs", type=int, default=-1, help="Procesos en paralelo")
    p.set_defaults(func=cmd_prepare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
