r"""Avalia os seis modelos do piloto v1 em seus testes externos sem treinar novamente.

Salve em scripts/evaluate_pilot_v1.py e execute na raiz do projeto:
    .\.venv\Scripts\python.exe scripts/evaluate_pilot_v1.py
"""
from __future__ import annotations

import csv
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "processed" / "v1" / "pilot_seed42" / "color"
WEIGHTS_ROOT = ROOT / "runs" / "detect"
OUTPUT_ROOT = ROOT / "runs" / "eval_pilot_v1"
CSV_PATH = OUTPUT_ROOT / "comparativo_teste_externo.csv"

EXPERIMENTS = (
    ("a_real", "rodada_a", "real", "YouTube"),
    ("a_synthetic", "rodada_a", "synthetic", "YouTube"),
    ("a_hybrid", "rodada_a", "hybrid", "YouTube"),
    ("b_real", "rodada_b", "real", "Local"),
    ("b_synthetic", "rodada_b", "synthetic", "Local"),
    ("b_hybrid", "rodada_b", "hybrid", "Local"),
)

FIELDS = ("experimento", "rodada", "treino", "dominio_teste", "imagens_teste",
          "precision", "recall", "map50", "map50_95", "map50_azul",
          "map50_vermelha", "map50_branca")


def save_csv(rows: list[dict]) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows: list[dict] = []
    for number, (short, rodada, scenario, domain) in enumerate(EXPERIMENTS, start=1):
        name = f"piloto_v1_{short}_960_seed42"
        weights = WEIGHTS_ROOT / name / "weights" / "best.pt"
        yaml_path = BASE / rodada / scenario / "data.yaml"
        if not weights.is_file() or not yaml_path.is_file():
            raise FileNotFoundError(f"Pesos ou YAML ausentes em {name}: {weights} | {yaml_path}")

        print(f"\n========== TESTE EXTERNO {number}/6: {name} => {domain} ==========", flush=True)
        model = YOLO(str(weights))
        metrics = model.val(
            data=str(yaml_path),
            split="test",   # nunca usar valid para os resultados externos
            imgsz=960,
            batch=1,
            device=0,
            plots=True,
            project=str(OUTPUT_ROOT.resolve()),  # absoluto: evita aninhar em runs/detect
            name=f"{name}_test_{domain.lower()}",
            exist_ok=False,
        )

        class_ap50 = {int(c): float(ap) for c, ap in zip(
            metrics.box.ap_class_index, metrics.box.ap50
        )}
        count_test = 121 if rodada == "rodada_a" else 120
        row = {
            "experimento": name,
            "rodada": rodada,
            "treino": scenario,
            "dominio_teste": domain,
            "imagens_teste": count_test,
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "map50_azul": class_ap50.get(0, 0.0),
            "map50_vermelha": class_ap50.get(1, 0.0),
            "map50_branca": class_ap50.get(2, 0.0),
        }
        rows.append(row)
        save_csv(rows)  # salva parciais mesmo se um teste posterior falhar
        print(f"RESUMO: mAP50={row['map50']:.4f}, mAP50-95={row['map50_95']:.4f}, "
              f"P={row['precision']:.4f}, R={row['recall']:.4f}", flush=True)

    print(f"\nCONCLUIDO: seis testes externos. Comparativo salvo em: {CSV_PATH}", flush=True)


if __name__ == "__main__":
    main()
