#!/usr/bin/env python3
"""Boccia Vision: avalia os 6 modelos do piloto em sintéticos não usados no treino.

Execute na raiz do projeto:
    python scripts/avaliar_transferencia_sintetico_v1.py

As imagens são inéditas para o treino dos 6 modelos, mas compartilham ambientes
virtuais com imagens usadas para treinar os modelos synthetic/hybrid.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_pilot_v1 import load_samples, write_item  # noqa: E402
from ultralytics import YOLO  # noqa: E402

PILOT = ROOT / "data/processed/v1/pilot_seed42/color"
MANIFEST = PILOT / "split_manifest.json"
SYN_TEST = PILOT / "synthetic_holdout"
EVAL = ROOT / "runs/eval_pilot_v1/synthetic_holdout"
SCENARIOS = ("real", "synthetic", "hybrid")
FOLDS = ("a", "b")


def prepare_synthetic_holdout() -> Path:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("class_mode") != "color" or manifest.get("split_seed") != 42:
        raise ValueError("Manifesto incompatível com o piloto v1/color/seed42")

    used = set()
    for fold in manifest["folds"].values():
        for scenario in fold["scenarios"].values():
            used.update(item["image"] for item in scenario["train"] if item["source"] == "synthetic")
            # Não incluir também exemplos sintéticos eventualmente presentes em val/test.
            for split in ("valid", "test"):
                used.update(item["image"] for item in scenario[split] if item["source"] == "synthetic")

    synthetic = [s for s in load_samples(ROOT, "v1") if s.source == "synthetic"]
    remaining = [s for s in synthetic if s.image.relative_to(ROOT).as_posix() not in used]
    if len(synthetic) != 121 or len(remaining) != 61:
        raise ValueError(f"Esperadas 121 imagens sintéticas e 61 não usadas; obtidas {len(synthetic)} e {len(remaining)}")
    if len({s.image_sha256 for s in remaining}) != len(remaining):
        raise ValueError("Imagens sintéticas repetidas no conjunto de teste")

    existing_images = SYN_TEST / "test/images"
    if SYN_TEST.exists():
        actual = {p.name for p in existing_images.iterdir() if p.is_file()} if existing_images.exists() else set()
        expected = {f"synthetic__{s.image.name}" for s in remaining}
        if actual != expected or not (SYN_TEST / "data.yaml").is_file():
            raise FileExistsError(f"Pasta preexistente incompatível (não será sobrescrita): {SYN_TEST}")
    else:
        for s in remaining:
            write_item(s, "test", SYN_TEST, "color")
        yaml = (f'path: "{SYN_TEST.resolve().as_posix()}"\n'
                'train: test/images\nval: test/images\ntest: test/images\n'
                'nc: 3\nnames: ["blue_ball", "red_ball", "white_ball"]\n')
        (SYN_TEST / "data.yaml").write_text(yaml, encoding="utf-8")
        (SYN_TEST / "holdout_manifest.json").write_text(json.dumps({
            "source_manifest": str(MANIFEST.relative_to(ROOT).as_posix()),
            "test_count": len(remaining),
            "test_images": [s.image.relative_to(ROOT).as_posix() for s in remaining],
            "excluded_synthetic_images": len(used),
            "note": "Amostras não treinadas; ambientes virtuais podem ser os mesmos, portanto teste exploratório.",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return SYN_TEST / "data.yaml"


def main() -> None:
    yaml = prepare_synthetic_holdout()
    EVAL.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in FOLDS:
        for scenario in SCENARIOS:
            name = f"piloto_v1_{fold}_{scenario}_960_seed42"
            weights = ROOT / "runs/detect" / name / "weights/best.pt"
            if not weights.is_file():
                raise FileNotFoundError(f"Checkpoint não encontrado: {weights}")
            print(f"\n{'='*65}\nAvaliando {name} em 61 imagens sintéticas inéditas\n{'='*65}", flush=True)
            result = YOLO(str(weights)).val(
                data=str(yaml), split="test", imgsz=960, batch=1,
                device=0, project=str(EVAL), name=name, exist_ok=True,
                plots=True,
            )
            ap_by_class = {int(class_id): float(ap) for class_id, ap in zip(result.box.ap_class_index, result.box.ap50)}
            if set(ap_by_class) != {0, 1, 2}:
                raise RuntimeError(f"Esperados AP50 das 3 classes; obtidas {sorted(ap_by_class)}")
            rows.append({
                "experimento": name, "rodada": f"rodada_{fold}",
                "treino": scenario, "dominio_teste": "Sintetico_holdout",
                "imagens_teste": 61,
                "precision": float(result.box.mp), "recall": float(result.box.mr),
                "map50": float(result.box.map50), "map50_95": float(result.box.map),
                "map50_azul": ap_by_class[0], "map50_vermelha": ap_by_class[1], "map50_branca": ap_by_class[2],
            })

    output = EVAL / "comparativo_teste_sintetico.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nConcluído! Arquivo: {output}", flush=True)
    print("Os 61 frames são inéditos para treino, mas NÃO representam ambientes virtuais independentes.")


if __name__ == "__main__":
    main()
