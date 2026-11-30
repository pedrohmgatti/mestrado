"""Confere a base UCSD Ped2 depois do download (etapa 1 do PLANO_EXECUCAO.txt).

Uso (a partir de mineracao_dados/atividade_2):  python src/checar_base.py

Imprime frames e frames anômalos por vídeo e confere:
* os totais esperados do Ped2 (treino 16 vídeos / 2550 frames; teste 12 / 2010);
* se o rótulo por frame (intervalos do UCSDped2.m) bate com as máscaras *_gt
  (frame anômalo <=> máscara com algum pixel marcado).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ucsd import carregar_ped2  # noqa: E402

ESPERADO = {"videos_treino": 16, "frames_treino": 2550, "videos_teste": 12, "frames_teste": 2010}


def main() -> None:
    d = carregar_ped2()
    tam = {v.shape[1:] for v in d["treino"] + d["teste"]}
    obtido = {
        "videos_treino": len(d["treino"]), "frames_treino": sum(map(len, d["treino"])),
        "videos_teste": len(d["teste"]), "frames_teste": sum(map(len, d["teste"])),
    }
    print(f"Resolução dos frames: {tam}\n")

    print(f"{'vídeo':<9}{'frames':>7}{'anômalos':>10}{'%':>7}   intervalo   máscara bate?")
    divergencias = 0
    for nome, y, m in zip(d["nomes_teste"], d["y_teste"], d["mascaras"]):
        idx = np.flatnonzero(y)
        intervalo = f"{idx[0] + 1}-{idx[-1] + 1}" if len(idx) else "-"
        if m is None:
            bate = "sem máscara"
        else:
            n_dif = int(((m.reshape(len(m), -1).any(1)).astype(int) != y).sum())
            divergencias += n_dif
            bate = "sim" if n_dif == 0 else f"NÃO ({n_dif} frames)"
        print(f"{nome:<9}{len(y):>7}{int(y.sum()):>10}{100 * y.mean():>6.0f}%   {intervalo:<11} {bate}")

    y_all = np.concatenate(d["y_teste"])
    print(f"\nTeste: {int(y_all.sum())} de {len(y_all)} frames anômalos ({100 * y_all.mean():.1f}%)")

    print("\nConferência dos totais:")
    ok = True
    for k, v in ESPERADO.items():
        ok &= obtido[k] == v
        print(f"  {k:<14} esperado {v:>5}  obtido {obtido[k]:>5}  {'ok' if obtido[k] == v else 'DIFERENTE'}")
    print(f"  rótulo x máscara: {divergencias} frames divergentes")
    print("\nBASE OK" if ok and divergencias == 0 else "\nATENÇÃO: há diferenças, ver acima")


if __name__ == "__main__":
    main()
