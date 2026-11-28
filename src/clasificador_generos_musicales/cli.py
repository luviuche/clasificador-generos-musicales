"""Línea de comandos: ``uv run cgm <comando>``.

cgm prepare         # descarga GTZAN y extrae features → data/processed/gtzan_segments.npz
cgm train-classic   # Cap. 5: CV agrupada + test → results/classic.json, figuras, modelo
cgm train-cnn       # Cap. 6: CNN log-Mel + early stopping → results/cnn.json, figuras, modelo
cgm robustness      # test degradado (ruido, volumen, micrófono) → results/robustez.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import config, data

DATASET_FILE = config.PROCESSED_DIR / "gtzan_segments.npz"
RESULTS_DIR = Path("results")


def cmd_prepare(args: argparse.Namespace) -> None:
    genres_dir = data.find_genres_dir(args.source) if args.source else data.download_gtzan()
    index = data.build_index(genres_dir)
    print(f"{len(index)} pistas encontradas en {genres_dir}")
    ds = data.extract_dataset(index, n_jobs=args.jobs)
    ds.save(DATASET_FILE)
    n_tracks = len(set(ds.track_id))
    print(f"{len(ds.y)} segmentos de {n_tracks} pistas → {DATASET_FILE}")
    print(f"X_feat {ds.X_feat.shape} · X_mel {ds.X_mel.shape}")


def cmd_train_classic(args: argparse.Namespace) -> None:
    import joblib

    from . import classic, evaluate, features

    ds = data.SegmentDataset.load(DATASET_FILE)
    masks = data.split_tracks(ds.track_id, ds.y)
    # Los modelos clásicos no necesitan validación aparte: la CV la hace sobre train+val.
    dev, test = ds.subset(masks["train"] | masks["val"]), ds.subset(masks["test"])
    print(f"dev: {len(set(dev.track_id))} pistas · test: {len(set(test.track_id))} pistas")

    zoo = classic.model_zoo()
    if args.models:
        zoo = {k: v for k, v in zoo.items() if k in args.models}

    results, fitted = {}, {}
    for name, (pipe, grid) in zoo.items():
        r = classic.tune(name, pipe, grid, dev.X_feat, dev.y, dev.track_id)
        ev = evaluate.evaluate_proba(r.estimator.predict_proba(test.X_feat), test.y, test.track_id)
        fitted[name] = (r, ev)
        results[name] = {
            "best_params": {k: v for k, v in r.best_params.items()},
            "cv_mean": r.cv_mean,
            "cv_std": r.cv_std,
            "test_segment": ev["segment"],
            "test_track": ev["track"],
            "fit_seconds": round(r.fit_seconds, 1),
        }
        print(
            f"{name:15s} CV {r.cv_mean:.3f} ± {r.cv_std:.3f} | "
            f"test seg {ev['segment']['accuracy']:.3f} · pista {ev['track']['accuracy']:.3f} "
            f"| {r.best_params} ({r.fit_seconds:.0f} s)"
        )

    # El mejor se elige por CV, nunca por test.
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best_r, best_ev = fitted[best_name]
    out = {"models": results, "best": best_name}

    if "SVM-RBF" in fitted:
        leak = classic.leakage_experiment(
            fitted["SVM-RBF"][0].base_estimator, dev.X_feat, dev.y, dev.track_id
        )
        out["leakage_svm"] = {k: {"mean": m, "std": s} for k, (m, s) in leak.items()}
        for k, (m, s) in leak.items():
            print(f"Fuga · CV {k}: {m:.3f} ± {s:.3f}")

    if args.models:
        print("Corrida parcial (--models): no se guardan resultados, figuras ni modelo.")
        return

    figs = config.FIGURES_DIR
    evaluate.plot_confusion(
        best_ev["y_track"],
        best_ev["pred_track"],
        figs / "cm_clasico.pdf",
        title=f"{best_name} (test, por pista)",
    )
    if "Random Forest" in fitted:
        rf = fitted["Random Forest"][0].estimator.named_steps["clf"]
        evaluate.plot_feature_importance(
            rf.feature_importances_, features.feature_names(), figs / "rf_importancia.pdf"
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "classic.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8"
    )
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_r.estimator, config.MODELS_DIR / "classic_final.joblib", compress=3)
    print(f"Mejor por CV: {best_name} → {config.MODELS_DIR / 'classic_final.joblib'}")


def cmd_train_cnn(args: argparse.Namespace) -> None:
    from . import cnn, evaluate

    ds = data.SegmentDataset.load(DATASET_FILE)
    masks = data.split_tracks(ds.track_id, ds.y)  # misma partición que los modelos clásicos
    tr, va, te = (ds.subset(masks[k]) for k in ("train", "val", "test"))
    cfg = cnn.TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout=args.dropout,
        patience=args.patience,
        augment=not args.no_augment,
        seed=args.seed,
    )
    device = cnn.default_device()
    n_params = cnn.count_parameters(cnn.GenreCNN(dropout=cfg.dropout))
    print(f"Dispositivo: {device} · parámetros: {n_params:,} · {cfg}")
    print(f"train {len(tr.y)} seg · val {len(va.y)} seg · test {len(te.y)} seg")

    res = cnn.train(tr.X_mel, tr.y, va.X_mel, va.y, cfg, device)
    ev_val = evaluate.evaluate_proba(
        cnn.predict_proba(res.model, va.X_mel, res.norm), va.y, va.track_id
    )
    # El test se toca una sola vez, al final.
    ev = evaluate.evaluate_proba(
        cnn.predict_proba(res.model, te.X_mel, res.norm), te.y, te.track_id
    )
    print(
        f"Mejor época {res.best_epoch} ({res.seconds:.0f} s) | "
        f"val pista {ev_val['track']['accuracy']:.3f} | "
        f"test seg {ev['segment']['accuracy']:.3f} · pista {ev['track']['accuracy']:.3f} "
        f"(F1 {ev['track']['f1_macro']:.3f})"
    )

    name = args.name
    out = {
        "train_config": cfg.__dict__,
        "parameters": n_params,
        "device": str(device),
        "best_epoch": res.best_epoch,
        "seconds": round(res.seconds, 1),
        "val_segment": ev_val["segment"],
        "val_track": ev_val["track"],
        "test_segment": ev["segment"],
        "test_track": ev["track"],
        "history": res.history,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    evaluate.plot_training_curves(
        res.history, res.best_epoch, config.FIGURES_DIR / f"curvas_{name}.pdf"
    )
    evaluate.plot_confusion(
        ev["y_track"],
        ev["pred_track"],
        config.FIGURES_DIR / f"cm_{name}.pdf",
        title="CNN log-Mel (test, por pista)",
    )
    cnn.save(config.MODELS_DIR / f"{name}_final.pt", res, cfg)
    print(f"→ results/{name}.json · {config.MODELS_DIR / f'{name}_final.pt'}")


def cmd_robustness(args: argparse.Namespace) -> None:
    from . import evaluate, predict, robustness

    ds = data.SegmentDataset.load(DATASET_FILE)
    masks = data.split_tracks(ds.track_id, ds.y)
    test_ids = set(ds.track_id[masks["test"]])
    genres_dir = data.find_genres_dir(args.source) if args.source else data.download_gtzan()
    index = data.build_index(genres_dir)
    index = index[index["track_id"].isin(test_ids)].reset_index(drop=True)
    print(f"{len(index)} pistas de test · condiciones: {list(robustness.CONDITIONS)}")

    predictors = {
        "SVM (features diseñados)": predict.Predictor("classic"),
        "CNN (log-Mel)": predict.Predictor("cnn"),
    }
    df = robustness.run(index, predictors, n_jobs=args.jobs)
    table = df.pivot(index="condición", columns="modelo", values="accuracy")
    print(table.loc[list(robustness.CONDITIONS)].round(3).to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "robustez.json").write_text(
        json.dumps(df.to_dict(orient="records"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    evaluate.plot_robustness(df, config.FIGURES_DIR / "robustez.pdf")
    print("→ results/robustez.json · report/figures/robustez.pdf")


def main() -> None:
    # La consola de Windows usa cp1252 por defecto y falla con caracteres como "→" o "±".
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="cgm", description="Clasificador de géneros musicales")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Descargar GTZAN y extraer features")
    p.add_argument("--source", help="Carpeta local de GTZAN (si no, se descarga de Kaggle)")
    p.add_argument("--jobs", type=int, default=-1, help="Procesos en paralelo")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train-classic", help="Modelos clásicos (Cap. 5)")
    p.add_argument("--models", nargs="*", help="Subconjunto de modelos (por defecto, todos)")
    p.set_defaults(func=cmd_train_classic)

    p = sub.add_parser("train-cnn", help="CNN sobre log-Mel (Cap. 6)")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--no-augment", action="store_true", help="Desactiva el aumento de datos")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--name", default="cnn", help="Prefijo de resultados/figuras/modelo")
    p.set_defaults(func=cmd_train_cnn)

    p = sub.add_parser("robustness", help="Test degradado: ruido, volumen, banda, micrófono")
    p.add_argument("--source", help="Carpeta local de GTZAN (si no, caché de Kaggle)")
    p.add_argument("--jobs", type=int, default=-1, help="Procesos en paralelo")
    p.set_defaults(func=cmd_robustness)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
