
from pathlib import Path
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from PIL import Image
from io import BytesIO
import csv
import re

ROOT = Path(__file__).resolve().parent.parent

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT = (
    ROOT / "runs" / "review_exports" / TIMESTAMP
)

MAX_IMAGE_SIZE = 1600
JPEG_QUALITY = 85
MAX_CSV_SIZE = 5 * 1024 * 1024

GROUPS = {
    "01_Fichas_Individuais": (
        "model_cards_v01", 1
    ),
    "02_Comparacao_Quantitativa": (
        "analysis_v01", 1
    ),
    "03_Caracterizacao_Datasets": (
        "dataset_analysis_v01", 1
    ),
    "04_a_07_Analises_Complementares": (
        "extended_analysis_v01", 2
    ),
}

KEEP_EXTENSIONS = {".json", ".md", ".txt"}
CARD_GROUP = "01_Fichas_Individuais"


def latest_generations(folder, limit):
    if not folder.exists():
        return []

    return sorted(
        (
            p for p in folder.iterdir()
            if p.is_dir()
            and re.match(r"^\d{8}", p.name)
        ),
        key=lambda p: p.name,
        reverse=True
    )[:limit]


def full_generic_batch(generation):
    images = {p.stem for p in (generation / "generic/png").glob("generic_*.png")}
    pdfs = {p.stem for p in (generation / "generic/pdf").glob("generic_*.pdf")}
    return (
        len(images) == 30 and images == pdfs
        and (generation / "Apendice_A_Generic.pdf").is_file()
        and all((generation / name).is_file() for name in
                ("model_cards_summary.csv", "coverage.csv", "generation_config.json"))
    )


def convert_image(path):
    with Image.open(path) as img:
        img = img.convert("RGBA")

        background = Image.new(
            "RGB", img.size, "white"
        )

        background.paste(
            img, mask=img.getchannel("A")
        )

        background.thumbnail(
            (MAX_IMAGE_SIZE, MAX_IMAGE_SIZE),
            Image.Resampling.LANCZOS
        )

        buffer = BytesIO()

        background.save(
            buffer,
            format="JPEG",
            quality=JPEG_QUALITY,
            optimize=True
        )

        return buffer.getvalue()


def export_group(name, folder, limit, *, root=ROOT, output=OUTPUT):
    cards = name == CARD_GROUP
    generations = latest_generations(
        root / "runs" / folder, None if cards else limit
    )
    if cards:
        generations = [p for p in generations if full_generic_batch(p)][:limit]

    if not generations:
        print(f"[AVISO] Sem geração com 30 fichas Generic: {folder}" if cards else f"[AVISO] Sem geracoes: {folder}")
        return

    zip_path = output / f"{name}.zip"

    manifest = []
    included = 0
    skipped = 0

    with ZipFile(
        zip_path, "x",
        compression=ZIP_DEFLATED,
        compresslevel=6
    ) as archive:

        for generation in generations:
            for path in sorted(generation.rglob("*")):

                if not path.is_file():
                    continue

                extension = path.suffix.lower()
                within = path.relative_to(generation)
                if cards and (within.parts[0] == "color" or within.name == "Apendice_B_Color.pdf"):
                    continue
                card_pdf = cards and extension == ".pdf" and (
                    within.parts[:2] == ("generic", "pdf") or within.as_posix() == "Apendice_A_Generic.pdf"
                )

                relative = (
                    Path(generation.name)
                    / path.relative_to(generation)
                )

                original_size = path.stat().st_size
                exported_size = 0
                exported_name = ""
                status = "omitido"

                if extension == ".png" and (not cards or within.parts[:2] == ("generic", "png")):

                    data = convert_image(path)

                    target = relative.with_suffix(
                        ".jpg"
                    ).as_posix()

                    archive.writestr(target, data)

                    exported_size = len(data)
                    exported_name = target
                    status = "convertido"

                elif card_pdf:
                    archive.write(path, relative.as_posix(), compress_type=ZIP_STORED)
                    exported_size = original_size
                    exported_name = relative.as_posix()
                    status = "preservado"

                elif (
                    extension in KEEP_EXTENSIONS
                    or (
                        extension == ".csv"
                        and (cards or original_size <= MAX_CSV_SIZE)
                    )
                ):
                    archive.write(
                        path, relative.as_posix()
                    )

                    exported_size = original_size
                    exported_name = relative.as_posix()
                    status = "preservado"

                if status == "omitido":
                    skipped += 1
                else:
                    included += 1

                manifest.append({
                    "original": relative.as_posix(),
                    "exportado": exported_name,
                    "status": status,
                    "bytes_original": original_size,
                    "bytes_exportado": exported_size
                })

        manifest_path = output / f"{name}_manifest.csv"

        with manifest_path.open(
            "x", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "original",
                    "exportado",
                    "status",
                    "bytes_original",
                    "bytes_exportado"
                ]
            )

            writer.writeheader()
            writer.writerows(manifest)

        archive.write(
            manifest_path, "manifest_exportacao.csv"
        )

        test_results = root / "runs/local_artifacts/reports/test_results.txt"
        if not test_results.is_file():
            test_results = root / "test_results.txt"

        if test_results.exists():
            archive.write(
                test_results, "test_results.txt"
            )

    with ZipFile(zip_path, "r") as archive:
        if archive.testzip() is not None:
            raise RuntimeError(
                f"ZIP invalido: {zip_path}"
            )

    size_mb = zip_path.stat().st_size / 1024**2

    print(f"\n[OK] {name}")
    print(f"  Incluidos: {included}")
    print(f"  Omitidos: {skipped}")
    print(f"  Tamanho: {size_mb:.2f} MB")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for name, (folder, limit) in GROUPS.items():
        export_group(name, folder, limit)

    print("\nEXPORTACAO CONCLUIDA")
    print(f"Diretorio: {OUTPUT}")

    total = 0

    for path in sorted(OUTPUT.glob("*.zip")):
        size = path.stat().st_size / 1024**2
        total += size
        print(f"{path.name}: {size:.2f} MB")

    print(f"\nTotal: {total:.2f} MB")


if __name__ == "__main__":
    main()
