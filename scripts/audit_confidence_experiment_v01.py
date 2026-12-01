"""Boccia Vision: auditoria de confiança dos 18 modelos Generic.

Execute na raiz do repositório com --run. Sem --run, apenas mostra o plano.
Compatibilidade: ultralytics==8.4.216 (API do DetectionValidator conferida).
Uma validação por checkpoint; matrizes recalculadas a partir das mesmas
predições pós-processadas, com IoU de associação fixo (0.50 por padrão).
Não altera pesos, dados de treino, nem resultados originais.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

VERSION = "8.4.216"
SEEDS = (13, 18, 42, 123, 2026)
SOURCES = ("real", "synthetic", "hybrid")
AUGS = ("off", "on")
BASE_CONF = 0.001
DEFAULT_CONFS = (0.001, 0.10, 0.25, 0.50, 0.75)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                   help="Raiz do boccia-vision (padrão: pasta acima de scripts/).")
    p.add_argument("--runs-dir", type=Path, default=Path("runs/experiment_v01"))
    p.add_argument("--data-dir", type=Path, default=Path("data/processed/experiment_v01_seed42/generic"))
    p.add_argument("--output", type=Path, default=None, help="Pasta nova de saída, relativa à raiz ou absoluta.")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    p.add_argument("--augmentation", choices=("off", "on", "both"), default="both")
    p.add_argument("--confs", type=float, nargs="+", default=list(DEFAULT_CONFS))
    p.add_argument("--device", default="cpu", help="cpu ou índice de UMA GPU (ex.: 0).")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--match-iou", type=float, default=0.50)
    p.add_argument("--nms-iou", type=float, default=0.70)
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--no-optimal", action="store_true", help="Não acrescentar o limiar de pico da curva F1.")
    p.add_argument("--run", action="store_true", help="Executar; sem esta opção, apenas planejar.")
    return p


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def ratio(a, b):
    return a / b if b else 0.0


def counts(matrix):
    if matrix.shape != (2, 2):
        raise RuntimeError(f"Esperada matriz Generic 2x2, obtida {matrix.shape}.")
    return int(matrix[0, 0]), int(matrix[0, 1]), int(matrix[1, 0])


def scores(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn, "precision_at_conf": ratio(tp, tp + fp),
            "recall_at_conf": ratio(tp, tp + fn), "f1_at_conf": ratio(2 * tp, 2 * tp + fp + fn)}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def plan(args):
    augs = AUGS if args.augmentation == "both" else (args.augmentation,)
    jobs = []
    for seed, source, aug in itertools.product(dict.fromkeys(args.seeds), dict.fromkeys(args.sources), augs):
        name = f"generic_{source}_aug_{aug}_seed{seed}"
        run = args.root / args.runs_dir / name
        data = args.root / args.data_dir / source / "data.yaml"
        jobs.append({"run": name, "seed": seed, "source": source, "augmentation": aug,
                     "weights": run / "weights/best.pt", "data": data, "job_file": run / "job.json"})
    return jobs


def audit_job(job, args, dest, YOLO, DetectionValidator, ConfusionMatrix, smooth, np):
    samples = []

    class AuditValidator(DetectionValidator):
        def update_metrics(self, preds, batch):
            # Capture the postprocessed boxes and GT in the validator's common
            # coordinate system before native metric processing. No extra inference.
            for i, pred in enumerate(preds):
                gt = self._prepare_batch(i, batch)
                samples.append((str(gt["im_file"]),
                                {k: pred[k].detach().cpu().clone() for k in ("bboxes", "cls", "conf")},
                                {k: gt[k].detach().cpu().clone() for k in ("bboxes", "cls")}))
            return super().update_metrics(preds, batch)

    run_dir = dest / job["run"]
    run_dir.mkdir()
    model = YOLO(str(job["weights"]))
    if len(model.names) != 1:
        raise RuntimeError("Checkpoint não é Generic (esperada uma única classe).")
    model_name = model.names[0]
    start = time.perf_counter()
    metrics = model.val(validator=AuditValidator, data=str(job["data"]), split="val",
                        imgsz=args.imgsz, batch=args.batch, device=args.device, workers=0,
                        conf=BASE_CONF, iou=args.nms_iou, max_det=args.max_det,
                        rect=False, quantize=32, augment=False, single_cls=False, agnostic_nms=False,
                        plots=True, save_json=False, save_txt=False, verbose=False,
                        project=str(run_dir), name="baseline", exist_ok=True)
    if not samples:
        raise RuntimeError("Nenhuma imagem foi capturada na validação.")
    if len({s[0] for s in samples}) != len(samples):
        raise RuntimeError("Imagens repetidas durante a validação; verificar dataset.")
    n_images = len(samples)
    n_gt = sum(len(s[2]["cls"]) for s in samples)
    if not n_gt:
        raise RuntimeError("Nenhuma instância anotada; verificar data.yaml.")
    if (n_images, n_gt) != (125, 1006):
        print(f"AVISO: {n_images} imagens / {n_gt} GT; referência histórica: 125 / 1006.", flush=True)
    # All curves computed at the low confidence, never at a truncated threshold.
    px = np.asarray(getattr(metrics.box, "px", []), dtype=float)
    curve = np.asarray(getattr(metrics.box, "f1_curve", []), dtype=float)
    optimal = None
    curve_peak = None
    if px.size and curve.size and curve.shape[-1] == px.size:
        mean_curve = np.atleast_2d(curve).mean(axis=0)
        smoothed = smooth(mean_curve, 0.1)  # as in BoxF1_curve.png in 8.4.216
        if np.isfinite(smoothed).all() and float(smoothed.max()) > 0:
            idx = int(np.argmax(smoothed))
            optimal = max(BASE_CONF, float(px[idx]))
            curve_peak = float(smoothed[idx])
            write_csv(run_dir / "f1_curve.csv", [
                {"confidence": float(x), "f1_raw": float(y), "f1_smoothed": float(z)}
                for x, y, z in zip(px, mean_curve, smoothed)])
    thresholds = {float(c): "fixed" for c in args.confs}
    thresholds.setdefault(BASE_CONF, "baseline")
    if not args.no_optimal:
        if optimal is not None:
            thresholds[optimal] = "fixed+optimal" if optimal in thresholds else "optimal"
        else:
            print("AVISO: pico de F1 indisponível; usando apenas limiares fixos.", flush=True)
    baseline_cm = metrics.confusion_matrix.matrix.copy()
    manifest_sha = None
    if job["job_file"].is_file():
        manifest_sha = json.loads(job["job_file"].read_text(encoding="utf-8-sig")).get("manifest_sha256")
    # A content-based fingerprint of the evaluated images and prepared GT,
    # independent of the image's parent path, helps check equal validation sets.
    fingerprints = []
    for path, _, gt in samples:
        h = hashlib.sha256()
        h.update(sha256(Path(path)).encode())
        h.update(gt["cls"].numpy().tobytes())
        h.update(gt["bboxes"].numpy().tobytes())
        fingerprints.append(h.hexdigest())
    val_sha = hashlib.sha256("\n".join(sorted(fingerprints)).encode()).hexdigest()
    meta = {"run": job["run"], "source": job["source"], "augmentation": job["augmentation"],
            "seed": job["seed"], "split": "val", "images": n_images, "gt_instances": n_gt,
            "match_iou": args.match_iou, "nms_iou": args.nms_iou, "max_det": args.max_det,
            "imgsz": args.imgsz, "device": args.device, "ultralytics": VERSION,
            "weights_sha256": sha256(job["weights"]), "manifest_sha256": manifest_sha,
            "validation_fingerprint": val_sha, "optimal_conf": optimal, "f1_curve_peak": curve_peak,
            "map50_baseline": float(metrics.box.map50), "map50_95_baseline": float(metrics.box.map)}
    rows = []
    details = []
    for conf, kind in sorted(thresholds.items()):
        cm = ConfusionMatrix(names={0: model_name})
        for path, pred, gt in samples:
            before = cm.matrix.copy()
            cm.process_batch(pred, gt, conf=conf, iou_thres=args.match_iou)
            tp, fp, fn = counts(cm.matrix - before)
            if tp + fn != len(gt["cls"]):
                raise RuntimeError("Inconsistência na contagem de anotações.")
            details.append({"run": job["run"], "confidence": conf, "threshold_type": kind,
                            "image": path, **scores(tp, fp, fn)})
        tp, fp, fn = counts(cm.matrix)
        if conf == BASE_CONF and args.match_iou == 0.50 and not np.array_equal(cm.matrix, baseline_cm):
            raise RuntimeError("Matriz recalculada em 0.001 não coincide com a matriz nativa; verificar versão/configuração.")
        out = run_dir / f"conf_{conf:.9f}".rstrip("0").rstrip(".")
        out.mkdir()
        cm.plot(save_dir=out, normalize=False)
        cm.plot(save_dir=out, normalize=True)
        write_csv(out / "matrix.csv", [{"predicted_true": model_name, "ball": tp, "background": fp},
                                      {"predicted_true": "background", "ball": fn, "background": 0}])
        rows.append({**meta, "confidence": conf, "threshold_type": kind,
                     **scores(tp, fp, fn), "fp_per_image": fp / n_images})
        print(f"  conf={conf:.6f} ({kind}) | TP={tp} FP={fp} FN={fn} F1={rows[-1]['f1_at_conf']:.4f}", flush=True)
    base = next(r for r in rows if r["confidence"] == BASE_CONF)
    for row in rows:
        row["fp_reduction_vs_0001"] = (base["fp"] - row["fp"]) / base["fp"] if base["fp"] else None
        row["recall_change_vs_0001"] = row["recall_at_conf"] - base["recall_at_conf"]
    write_csv(run_dir / "summary.csv", rows)
    write_csv(run_dir / "per_image.csv", details)
    write_json(run_dir / "metadata.json", {**meta, "weights": job["weights"], "data": job["data"],
                                          "elapsed_seconds": time.perf_counter() - start})
    return rows


def main():
    args = parser().parse_args()
    args.root = args.root.resolve()
    if any(not math.isfinite(c) or not BASE_CONF <= c < 1 for c in args.confs):
        raise SystemExit("Confianças devem estar no intervalo [0.001, 1).")
    if not (0 < args.match_iou <= 1 and 0 < args.nms_iou <= 1):
        raise SystemExit("IoU deve estar no intervalo (0, 1].")
    if min(args.threads, args.batch, args.imgsz, args.max_det) <= 0 or "," in args.device:
        raise SystemExit("Use valores positivos e apenas um dispositivo.")
    jobs = plan(args)
    dest = args.root / (args.output or Path("runs/confidence_audit_v01") / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    print(f"Modelos: {len(jobs)} | conf fixas: {sorted(set(args.confs) | {BASE_CONF})} | pico F1: {not args.no_optimal}")
    print(f"Saída: {dest}")
    missing = []
    for job in jobs:
        print(job["run"], flush=True)
        missing.extend(str(job[k]) for k in ("weights", "data") if not job[k].is_file())
    if missing:
        print("Arquivos não encontrados:\n" + "\n".join(sorted(set(missing))), file=sys.stderr)
        if args.run:
            return 2
    if not args.run:
        print("Dry-run: nenhuma inferência executada. Acrescente --run para iniciar.")
        return 0
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import ConfusionMatrix, smooth
    if ultralytics.__version__ != VERSION:
        raise SystemExit(f"Versão instalada: {ultralytics.__version__}. Esperada: {VERSION}. Não altere o ambiente sem verificar compatibilidade.")
    if args.device.lower() == "cpu":
        torch.set_num_threads(args.threads)
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "audit_config.json", vars(args))
    all_rows = []
    errors = []
    for i, job in enumerate(jobs, 1):
        print(f"\n[{i}/{len(jobs)}] {job['run']}", flush=True)
        try:
            all_rows.extend(audit_job(job, args, dest, YOLO, DetectionValidator, ConfusionMatrix, smooth, np))
            write_csv(dest / "summary_confidence.csv", all_rows)
        except Exception as exc:
            import traceback
            errors.append({"run": job["run"], "error": str(exc), "traceback": traceback.format_exc()})
            write_json(dest / "errors.json", errors)
            print(f"ERRO: {exc}", file=sys.stderr, flush=True)
    val_sets = sorted({r["validation_fingerprint"] for r in all_rows})
    write_json(dest / "audit_status.json", {"planned_models": len(jobs), "successful_models": len(jobs) - len(errors),
                                           "rows": len(all_rows), "failed_models": len(errors),
                                           "validation_fingerprints": val_sets})
    if len(val_sets) > 1:
        print("AVISO: fingerprints de validação diferentes. Confira as imagens/anotações antes de comparar os modelos.")
    print(f"Concluído: {len(jobs)-len(errors)}/{len(jobs)} modelos. Resultados em {dest}")
    return 1 if errors or len(val_sets) > 1 else 0


if __name__ == "__main__":
    sys.exit(main())
