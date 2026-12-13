"""Atualiza o gerador Boccia Vision para o layout editorial V04.
Execute na raiz do repositório: python atualizar_cards_v04.py --check
Depois: python atualizar_cards_v04.py
Não modifica dados, pesos, métricas ou arquivos de resultados.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import tempfile


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Trecho esperado não encontrado exatamente uma vez: {old[:100]!r}')
    return text.replace(old, new, 1)


FRONT = r'''
def appendix_front(mode, selected, date, *, guide=False):
    """Páginas iniciais A4, coerentes com a seleção efetivamente gerada."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    fig = Figure(figsize=(210 / 25.4, 297 / 25.4), facecolor='white')
    prefix = 'A' if mode == 'generic' else 'B'
    ink, muted, accent = '#0F172A', '#475569', '#2563EB'

    def label(y, value, size=11, bold=False, color=ink, x=.08):
        fig.text(x, y, value, ha='left', va='top', fontsize=size,
                 fontfamily='DejaVu Sans', weight='bold' if bold else 'normal', color=color)

    def paragraph(y, value, width=86, size=10):
        lines = wrap(value, width=width, break_long_words=False, break_on_hyphens=False)
        label(y, '\n'.join(lines), size=size)
        return y - len(lines) * .019 - .019

    fig.add_artist(Rectangle((.08, .95), .84, .004, color=accent, transform=fig.transFigure))
    if not guide:
        label(.925, 'BOCCIA VISION  /  EXPERIMENTO V01', 10, True, accent)
        label(.845, f'APÊNDICE {prefix}', 31, True)
        label(.765, 'Fichas individuais dos modelos\nexperimentais', 22, True)
        y = paragraph(.655, 'Boccia Vision: uma análise da contribuição de dados sintéticos para a detecção de bolas de bocha paralímpica.')
        label(y, 'Eduardo Alves Braz de Medeiros', 11, True)
        y = paragraph(y - .055, f'Este apêndice reúne {len(selected)} ficha(s) de {MODE_LABELS[mode].lower()} do experimento Boccia Vision 1.0. A numeração é fixa por composição, condição e semente.')
        complete = len(selected) == len(SOURCES) * len(AUGS) * len(SEEDS)
        if not complete or any(c.status != 'Completa' for c in selected):
            y = paragraph(y, 'Seleção parcial ou preliminar: as fichas ausentes ou incompletas não representam resultados adicionais.')
        for source in SOURCES:
            group = [c for c in selected if c.source == source]
            if group:
                ids = [card_number(c) for c in group]
                if len(group) == len(AUGS) * len(SEEDS):
                    id_text = f'{ids[0]}–{ids[-1]}'
                else:
                    id_text = f'{len(group)} ficha(s)'
                label(y, id_text, 12, True, SOURCES[source][1])
                label(y, f'{SOURCE_LABELS[source].capitalize()}', 11, x=.32)
                y -= .048
    else:
        label(.925, f'APÊNDICE {prefix}  /  GUIA DE INTERPRETAÇÃO', 10, True, accent)
        label(.865, 'Como interpretar as fichas', 24, True)
        sections = [
            ('A–B | Identificação e configuração', 'Cada ficha identifica uma execução individual: composição, aumento de dados e semente. Os parâmetros e contagens vêm dos registros experimentais.'),
            ('C | Indicadores de desempenho', 'Precisão, recall e mAP referem-se à melhor época (maior mAP50–95). O F1-score suavizado e o limiar individual vêm da auditoria de validação; o F1 por contagens pode diferir do pico suavizado. Δ mAP é mAP50 menos mAP50–95, em p.p.'),
            ('D–E | Curvas', 'Evolução das perdas e do mAP, além das curvas de precisão, recall, F1-score e precisão–recall. A linha tracejada indica a melhor época por mAP50–95. As imagens originais das curvas são preservadas.'),
            ('F | Matrizes de confusão', 'TP: verdadeiros positivos; FP: falsos positivos; FN: falsos negativos. A matriz original não é diretamente comparável à auditada, pois os parâmetros originais de confiança e IoU não foram verificados. A matriz auditada informa o limiar individual e o critério de pareamento.'),
            ('G | Resultados dos testes', 'Precisão, recall e F1-score (¹) são calculados com o limiar definido na validação, sem reajuste nos testes. mAP corresponde à avaliação experimental final na confiança inicial de 0,001. Teste de variação de aparência: independência espacial limitada.'),
            ('Rastreabilidade e leitura', 'O rodapé mantém o identificador computacional original. Os marcadores do PDF permitem localizar composição, condição e semente. Consulte generation_config.json para fontes, ordem e hashes.'),
        ]
        y = .795
        for title, body in sections:
            label(y, title, 11, True, accent)
            y = paragraph(y - .029, body, width=93, size=9.3)
    label(.055, f'Boccia Vision 1.0  /  Apêndice {prefix}  /  Versão editorial {LAYOUT_VERSION}  /  {date}', 8, color=muted)
    return fig


def assemble_appendix(target, mode, selected, date):
    """Reúne as fichas individuais, sem rasterizá-las, e cria os marcadores."""
    import fitz

    with fitz.open() as document:
        for guide in (False, True):
            page = appendix_front(mode, selected, date, guide=guide)
            with BytesIO() as buffer:
                page.savefig(buffer, format='pdf')
                with fitz.open(stream=buffer.getvalue(), filetype='pdf') as opening:
                    document.insert_pdf(opening)
            page.clear()
        toc = [[1, f'Identificação do Apêndice {"A" if mode == "generic" else "B"}', 1],
               [1, 'Guia de interpretação', 2]]
        last_source = last_aug = None
        for card in selected:
            page_number = len(document) + 1
            if card.source != last_source:
                toc.append([1, SOURCE_LABELS[card.source].capitalize(), page_number])
                last_source, last_aug = card.source, None
            if card.augmentation != last_aug:
                toc.append([2, AUG_LABELS[card.augmentation].capitalize(), page_number])
                last_aug = card.augmentation
            toc.append([3, f'{card_number(card)} — {card_title(card)}', page_number])
            pdf, _ = output_paths(target, card)
            with fitz.open(pdf) as individual:
                check(len(individual) == 1, f'Ficha com número inesperado de páginas: {card.name}')
                document.insert_pdf(individual)
        document.set_toc(toc)
        document.save(target / APPENDICES[mode], garbage=3, deflate=True)


'''.lstrip()


def update_generator(original):
    s = original
    def rep(old, new):
        nonlocal s
        s = replace_one(s, old, new)
    rep('import json\n', 'import json\nfrom io import BytesIO\nfrom textwrap import wrap\n')
    rep("VERSION = 'v01'\n", "VERSION = 'v01'\nLAYOUT_VERSION = 'V04'\n")
    rep("CURVES = {'BoxP_curve.png': 'Precision × Confidence', 'BoxR_curve.png': 'Recall × Confidence',\n          'BoxF1_curve.png': 'F1 × Confidence', 'BoxPR_curve.png': 'Precision × Recall'}", "CURVES = {'BoxP_curve.png': 'Precisão × Confiança', 'BoxR_curve.png': 'Recall × Confiança',\n          'BoxF1_curve.png': 'F1-score × Confiança', 'BoxPR_curve.png': 'Precisão × Recall'}\nSOURCE_LABELS = {'real': 'real', 'synthetic': 'sintético', 'hybrid': 'híbrido'}\nAUG_LABELS = {'off': 'sem aumento de dados', 'on': 'com aumento de dados'}\nMODE_LABELS = {'generic': 'Detecção genérica', 'color': 'Detecção por cor'}\nTEST_LABELS = {'test_real': 'Teste real', 'test_p1p2': 'Teste da partida local',\n               'test_synthetic': 'Teste sintético', 'test_blue': 'Teste de variação de aparência*'}")
    rep('def draw_card(card, generation_id, date, loss_limits):', '''def card_title(card):
    return f'Modelo {SOURCE_LABELS[card.source]} {AUG_LABELS[card.augmentation]} - Semente {card.seed}'


def card_number(card):
    """Numeração estável mesmo em gerações parciais."""
    index = (tuple(SOURCES).index(card.source) * len(AUGS) + AUGS.index(card.augmentation)) * len(SEEDS)
    prefix = 'A' if card.mode == 'generic' else 'B'
    return f'{prefix}{index + SEEDS.index(card.seed) + 1:02d}'


def draw_card(card, generation_id, date, loss_limits):''')
    rep('    origin, accent = SOURCES[card.source]', '    _, accent = SOURCES[card.source]')
    rep("    label(.05, .925, card.name, 17, bold=True)\n    label(.05, .901, f'{shown(card.architecture or None)}   /   {card.mode.title()}   /   {origin}   /   '\n                     f'Augmentation {card.augmentation.upper()}   /   Seed {card.seed}   /   Experimento {VERSION}', 9)", '''    label(.95, .960, card_number(card), 9, color=muted, bold=True, align='right')
    title = card_title(card)
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    size = 17
    available = fig.get_figwidth() * 72 * .89
    width = TextPath((0, 0), title, size=size,
                     prop=FontProperties(family='DejaVu Sans', weight='bold')).get_extents().width
    if width > available:
        size *= available / width
    label(.05, .925, title, size, bold=True)
    architecture = shown(card.architecture or None)
    if architecture.upper() == 'YOLO26S':
        architecture = 'YOLO26s'
    label(.05, .901, f'{architecture}   /   {MODE_LABELS[card.mode]}   /   Experimento {VERSION.upper()}', 9)''')
    for old, new in [
        ("('Precision', 'Recall', 'mAP50', 'mAP50–95', 'Δ mAP', 'F1 suavizado', 'Conf. do pico')", "('Precisão', 'Recall', 'mAP50', 'mAP50–95', 'Δ mAP', 'F1-score suavizado', 'Limiar de validação')"),
        ("f'{difference:.2f} pp'", "f'{difference:.2f} p.p.'"),
        ("pct(card.validation.get('peak_confidence'))]", "pct(card.validation.get('optimal_conf'))]"),
        ('Precision, Recall e mAP na melhor época. F1 suavizado e confiança vêm da auditoria de validação.', 'Precisão, recall e mAP na melhor época. F1-score suavizado e limiar de validação vêm da auditoria de validação.'),
        ("'Operacional · validação'", "'Validação com limiar individual'"),
        ("        confidence, iou = (pct(operational[k]) for k in ('confidence', 'match_iou'))", "        confidence = pct(operational['confidence'])\n        iou = f'{number(operational[\"match_iou\"], fraction=True):.2f}'.replace('.', ',')"),
        ("f'Conf. {confidence}   ·   IoU {iou}'", "f'Conf. {confidence}   ·   Pareamento: IoU > {iou}'"),
        ("f'Precision {precision}   ·   Recall {recall}   ·   F1 {f1}'", "f'Precisão {precision}   ·   Recall {recall}   ·   F1-score {f1}'"),
        ("('Dataset', 'Imagens', 'Precision op.', 'Recall op.', 'F1 op.', 'mAP50', 'mAP50–95')", "('Conjunto de teste', 'Imagens', 'Precisão¹', 'Recall¹', 'F1-score¹', 'mAP50', 'mAP50–95')"),
        ('for i, (test, title) in enumerate(TESTS.items()):', 'for i, (test, title) in enumerate(TEST_LABELS.items()):'),
        ("title if row else f'{title} · pendente'", "title if row else f'{title}†'"),
        ('Métricas operacionais no limiar da validação. mAP da avaliação baseline da auditoria corrigida.', '¹ Métricas calculadas com o limiar de confiança definido na validação. mAP da avaliação experimental final, com confiança inicial de 0,001.'),
    ]:
        rep(old, new)
    # Preserve the warning in partial cards, without overflowing the test-name column.
    rep("    label(.05, .120, '* Avaliação complementar de mudança de aparência, com limitação de independência espacial.',", "    if any(not card.tests.get(test) for test in TESTS):\n        label(.95, .120, '† Pendente', 7, color=muted, align='right')\n    label(.05, .120, '* Avaliação complementar de mudança de aparência, com limitação de independência espacial.',")
    s = re.sub(r"(label\(\.05, \.135, '[^\n]*'\s*,\s*)7(,\s*color=muted\))", lambda m: m[1]+'6.6'+m[2], s)
    rep('def generate(target, args, cards, chosen, timestamp):\n    from matplotlib.backends.backend_pdf import PdfPages\n    from matplotlib import rc_context', FRONT+'def generate(target, args, cards, chosen, timestamp):\n    import fitz  # Dependência do PDF, antes de criar arquivos.\n    from matplotlib import rc_context')
    start = s.index('            with PdfPages(target / APPENDICES[mode]) as appendix:')
    end = s.index('    summaries = [summary_row', start)
    s = s[:start]+'''            for card in selected:
                pdf, png = output_paths(target, card)
                page = None
                try:
                    page = draw_card(card, target.name, date, loss_limits)
                    page.savefig(pdf, dpi=args.dpi)
                    page.savefig(png, dpi=args.dpi)
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append({'run': card.name, 'error': str(exc)})
                    pdf.unlink(missing_ok=True)
                    png.unlink(missing_ok=True)
                else:
                    rendered.append(card)
                    print(f'Gerada: {pdf}')
                finally:
                    if page is not None:
                        page.clear()
            successful = [c for c in rendered if c.mode == mode]
            if successful:
                assemble_appendix(target, mode, successful, date)
'''+s[end:]
    rep('        version=VERSION, generation_id=target.name, generated=timestamp.isoformat(),', '        version=VERSION, layout_version=LAYOUT_VERSION, generation_id=target.name, generated=timestamp.isoformat(),\n        appendix_cards={c.name: card_number(c) for c in rendered},')
    rep('Operacionais no validation_optimal; mAP do baseline; CPU só para verificação.', 'Precisão, recall e F1-score com limiar de validação (validation_optimal); mAP da avaliação experimental final; CPU só para verificação.')
    # Confirm the complete computation, audit, graph and matrix block stays identical.
    def computation(t):
        return t[t.index('@lru_cache(maxsize=None)'):t.index('def draw_card(')].split('def card_title(')[0]
    if computation(s) != computation(original):
        raise ValueError('Bloco de cálculo/auditoria alterado inesperadamente.')
    ast.parse(s)
    return s


def update_tests(original):
    s = replace_one(original, "self.assertIn('20,00 pp', text)", """self.assertIn('20,00 p.p.', text)
        self.assertIn('Modelo híbrido com aumento de dados - Semente 42', text)
        self.assertIn('A26', text)
        self.assertIn('Precisão', text)
        self.assertIn('Precisão¹', text)
        self.assertIn('Validação com limiar individual', text)
        self.assertIn('Limiar de validação', text)""")
    s = replace_one(s, 'self.assertEqual(pages(appendix), 2)', """import fitz
        with fitz.open(appendix) as doc:
            self.assertEqual(len(doc), 4)
            toc = doc.get_toc()
            self.assertEqual(len(toc), 6)
            self.assertEqual(toc[-2][2], 3)
            self.assertEqual(toc[-1][2], 4)
            self.assertTrue(toc[-2][1].startswith('A26'))
            self.assertTrue(toc[-1][1].startswith('A27'))
            self.assertIn('APÊNDICE A', doc[0].get_text())
            self.assertIn('Como interpretar as fichas', doc[1].get_text())
        self.assertEqual(config['layout_version'], 'V04')""")
    ast.parse(s)
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--check', action='store_true', help='Valida e mostra a alteração prevista, sem gravar.')
    args = parser.parse_args()
    root = args.repo.resolve()
    paths = [root/'scripts/generate_model_cards.py', root/'tests/test_generate_model_cards.py', root/'requirements.txt']
    originals = [p.read_text(encoding='utf-8') for p in paths]
    if "LAYOUT_VERSION = 'V04'" in originals[0]:
        raise SystemExit('O gerador já contém a marca V04. Nenhum arquivo modificado.')
    requirements = originals[2]
    if not re.search(r'^\s*pymupdf\b', requirements, flags=re.I|re.M):
        requirements = requirements.rstrip()+'\nPyMuPDF>=1.24,<2\n'
    updated = [update_generator(originals[0]), update_tests(originals[1]), requirements]
    for path, old, new in zip(paths, originals, updated):
        print(f'{path.relative_to(root)}: {len(old.splitlines())} -> {len(new.splitlines())} linhas')
    print('Sintaxe Python e preservação do bloco computacional conferidas.')
    if args.check:
        print('Modo de conferência: nenhum arquivo gravado.')
        return
    # Stage every file before writing; leave originals in Git's working-tree history.
    for path, old in zip(paths, originals):
        if path.read_text(encoding='utf-8') != old:
            raise SystemExit(f'Arquivo mudou durante a preparação: {path}')
    temporary = []
    try:
        for path, new in zip(paths, updated):
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=path.parent, delete=False) as stream:
                temporary.append((Path(stream.name), path))
                stream.write(new)
        for tmp, path in temporary:
            tmp.replace(path)
    finally:
        for tmp, _ in temporary:
            tmp.unlink(missing_ok=True)
    print('Arquivos atualizados. Instale PyMuPDF e execute os testes antes de commitar.')


if __name__ == '__main__':
    main()
