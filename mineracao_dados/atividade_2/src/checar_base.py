"""Confere as bases UCSD Ped1 e Ped2 depois do download (etapa 1 do PLANO_EXECUCAO.txt).

Uso (a partir de mineracao_dados/atividade_2):  python src/checar_base.py

Imprime frames e frames anômalos por vídeo e confere:
* os totais esperados do Ped1 (treino 34 vídeos / 6800 frames; teste 36 / 7200)
  e do Ped2 (treino 16 vídeos / 2550 frames; teste 12 / 2010);
* se o rótulo por frame (intervalos de UCSDped{1,2}.m) bate com as máscaras *_gt
  disponíveis (frame anômalo <=> máscara com algum pixel marcado).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ucsd import carregar_subset, intervalos_oficiais  # noqa: E402

ESPERADO = {
    "ped1": {"videos_treino": 34, "frames_treino": 6800, "videos_teste": 36, "frames_teste": 7200},
    "ped2": {"videos_treino": 16, "frames_treino": 2550, "videos_teste": 12, "frames_teste": 2010},
}


def checar_subset(subset: str) -> bool:
    d = carregar_subset(subset)
    ivs = intervalos_oficiais(subset)
    tam = {v.shape[1:] for v in d["treino"] + d["teste"]}
    obtido = {
        "videos_treino": len(d["treino"]), "frames_treino": sum(map(len, d["treino"])),
        "videos_teste": len(d["teste"]), "frames_teste": sum(map(len, d["teste"])),
    }
    print(f"================ UCSD {subset.upper()} ================")
    print(f"Resolução dos frames: {tam}\n")

    print(f"{'vídeo':<9}{'frames':>7}{'anômalos':>10}{'%':>7}   {'intervalos':<18} máscara bate?")
    divergencias = 0
    for nome, y, m, iv in zip(d["nomes_teste"], d["y_teste"], d["mascaras"], ivs):
        intervalo = ", ".join(f"{a}-{b}" for a, b in iv) if iv else "-"
        if m is None:
            bate = "sem máscara"
        else:
            n_dif = int(((m.reshape(len(m), -1).any(1)).astype(int) != y).sum())
            divergencias += n_dif
            bate = "sim" if n_dif == 0 else f"NÃO ({n_dif} frames)"
        print(f"{nome:<9}{len(y):>7}{int(y.sum()):>10}{100 * y.mean():>6.0f}%   {intervalo:<18} {bate}")

    y_all = np.concatenate(d["y_teste"])
    n_com_mascara = sum(m is not None for m in d["mascaras"])
    print(f"\nTeste: {int(y_all.sum())} de {len(y_all)} frames anômalos ({100 * y_all.mean():.1f}%) "
          f"· máscaras disponíveis: {n_com_mascara}/{len(d['mascaras'])}")

    print("\nConferência dos totais:")
    ok = True
    for k, v in ESPERADO[subset].items():
        ok &= obtido[k] == v
        print(f"  {k:<14} esperado {v:>5}  obtido {obtido[k]:>5}  {'ok' if obtido[k] == v else 'DIFERENTE'}")
    print(f"  rótulo x máscara: {divergencias} frames divergentes\n")
    return ok and divergencias == 0


def main() -> None:
    ok_ped1 = checar_subset("ped1")
    ok_ped2 = checar_subset("ped2")
    print("BASE OK" if ok_ped1 and ok_ped2 else "ATENÇÃO: há diferenças, ver acima")


if __name__ == "__main__":
    main()
