#!/usr/bin/env python3
"""Corrige a figura 02 do ZIP de impressao sem modificar o original."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import zipfile

SOURCE = Path('runs/dataset_analysis_v01/20261201T133517_486599Z/presentation/03_4_tamanhos_960.pdf')
DEFAULT = Path('runs/presentation_v01/Boccia_Vision_Generic_V01_Figuras_Impressao.zip')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, help='ZIP original, caso tenha outro nome')
    args = parser.parse_args()
    candidates = [p for p in (DEFAULT, DEFAULT.with_name(DEFAULT.stem + '_PARCIAL.zip')) if p.is_file()]
    if args.zip is None and len(candidates) != 1:
        parser.error('Informe --zip com o caminho do pacote original (nenhum ou mais de um ZIP padrao encontrado).')
    original = args.zip if args.zip is not None else candidates[0]
    if not original.is_file() or not SOURCE.is_file():
        parser.error(f'Arquivo ausente: {original if not original.is_file() else SOURCE}. Execute na raiz do repositorio.')
    data = SOURCE.read_bytes()
    if not data.startswith(b'%PDF-'):
        parser.error('O arquivo de substituicao nao e um PDF valido pelo cabecalho.')
    output = original.with_name(original.stem + '_CORRIGIDO.zip')
    if output.exists():
        parser.error(f'Ja existe: {output}. Nenhum arquivo alterado.')
    with zipfile.ZipFile(original) as z:
        if z.testzip() is not None:
            raise RuntimeError('ZIP original corrompido.')
        reader = csv.DictReader(io.StringIO(z.read('manifesto.csv').decode('utf-8-sig')), delimiter=';')
        fields = reader.fieldnames
        rows = list(reader)
        matches = [r for r in rows if r['figura'] == '02']
        if len(matches) != 1 or matches[0]['status'] != 'selecionada':
            raise RuntimeError('Figura 02 selecionada nao encontrada no manifesto.')
        row = matches[0]
        old = 'figuras/' + row['arquivo_zip']
        new_name = '02_Distribuicao_tamanho_bolas.pdf'
        new = 'figuras/' + new_name
        if old not in z.namelist() or (new != old and new in z.namelist()):
            raise RuntimeError('Estrutura inesperada no ZIP original.')
        row.update(arquivo_zip=new_name, origem=SOURCE.as_posix(), bytes=str(len(data)), sha256=hashlib.sha256(data).hexdigest())
        manifest = io.StringIO()
        writer = csv.DictWriter(manifest, fieldnames=fields, delimiter=';')
        writer.writeheader(); writer.writerows(rows)
        tmp = output.with_name(output.name + '.tmp')
        if tmp.exists():
            raise RuntimeError(f'Arquivo temporario ja existe: {tmp}')
        try:
            with zipfile.ZipFile(tmp, 'x', compression=zipfile.ZIP_DEFLATED) as dest:
                for info in z.infolist():
                    if info.filename == old:
                        dest.writestr(new, data)
                    elif info.filename == 'manifesto.csv':
                        dest.writestr(info, manifest.getvalue().encode('utf-8-sig'))
                    else:
                        dest.writestr(info, z.read(info))
            with zipfile.ZipFile(tmp) as dest:
                if dest.testzip() is not None or dest.read(new) != data:
                    raise RuntimeError('Falha na verificacao do novo ZIP.')
            tmp.rename(output)
        finally:
            tmp.unlink(missing_ok=True)
    print(f'ZIP corrigido: {output}')
    print(f'Original preservado: {original}')
    print('Figura 02 substituida; manifesto atualizado.')

if __name__ == '__main__':
    main()
