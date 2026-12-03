"""Carregamento do UCSD Ped2 (frames e rótulos por frame)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "UCSD_Anomaly_Dataset.v1p2"
PED1 = RAW / "UCSDped1"
PED2 = RAW / "UCSDped2"
CACHE = ROOT / "data" / "processed" / "ped2_frames.npz"

H, W = 240, 360  # resolução original do Ped2


def _imagens(pasta: Path, ext: tuple[str, ...]) -> list[Path]:
    # ignora arquivos ocultos do macOS (._001.tif) presentes no tar original
    return sorted(p for p in pasta.iterdir()
                  if p.suffix.lower() in ext and not p.name.startswith("."))


def listar_clipes(split: str) -> list[Path]:
    """split = 'Train' ou 'Test'. Retorna as pastas TrainXXX / TestXXX (sem as *_gt)."""
    base = PED2 / split
    padrao = re.compile(rf"^{split}\d{{3}}$")
    return sorted(p for p in base.iterdir() if p.is_dir() and padrao.match(p.name))


def carregar_clipe(pasta: Path) -> np.ndarray:
    """Frames de um clipe como uint8 (T, H, W), tons de cinza."""
    frames = [np.asarray(Image.open(f).convert("L")) for f in _imagens(pasta, (".tif",))]
    return np.stack(frames).astype(np.uint8)


def carregar_frame(subset: str, split: str, clipe: str, frame_idx: int,
                   com_mascara: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """Carrega um único frame (0-indexado) de `UCSDped1` ou `UCSDped2` e, opcionalmente, sua máscara."""
    pasta = RAW / subset / split / clipe
    arquivos = _imagens(pasta, (".tif",))
    frame = np.asarray(Image.open(arquivos[frame_idx]).convert("L"), dtype=np.uint8)
    mascara = None
    if com_mascara:
        pasta_gt = pasta.with_name(pasta.name + "_gt")
        if pasta_gt.exists():
            arqs_gt = _imagens(pasta_gt, (".bmp", ".png", ".tif"))
            mascara = np.asarray(Image.open(arqs_gt[frame_idx]).convert("L")) > 0
    return frame, mascara


def intervalos_oficiais() -> list[tuple[int, int]]:
    """Intervalos anômalos por vídeo de teste (1-indexados, inclusivos) do UCSDped2.m.

    O arquivo lista, em ordem, linhas `TestVideoFile{end+1}.gt_frame = [a:b];`.
    É o rótulo por frame usado no protocolo padrão do Ped2.
    """
    texto = (PED2 / "Test" / "UCSDped2.m").read_text()
    return [(int(a), int(b)) for a, b in re.findall(r"gt_frame\s*=\s*\[(\d+):(\d+)\]", texto)]


def carregar_rotulos(pasta_teste: Path, n_frames: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Rótulo por frame (1 = anômalo), dos intervalos oficiais do UCSDped2.m, e as
    máscaras por pixel da pasta *_gt (usadas só para visualizar a localização)."""
    a, b = intervalos_oficiais()[int(pasta_teste.name[-3:]) - 1]
    y = np.zeros(n_frames, dtype=np.int8)
    y[a - 1:b] = 1
    pasta_gt = pasta_teste.with_name(pasta_teste.name + "_gt")
    mascaras = None
    if pasta_gt.exists():
        mascaras = np.stack([np.asarray(Image.open(f).convert("L")) > 0
                             for f in _imagens(pasta_gt, (".bmp", ".png", ".tif"))])
        assert len(mascaras) == n_frames, (pasta_gt, len(mascaras), n_frames)
    return y, mascaras


def carregar_ped2(usar_cache: bool = True) -> dict:
    """Carrega treino e teste do Ped2, com cache em data/processed/.

    Retorna dict com listas: treino, teste (uint8 T×H×W), y_teste (int8 T),
    mascaras (bool T×H×W ou None) e os nomes dos clipes.
    """
    if usar_cache and CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return {k: list(z[k]) for k in z.files}

    clipes_tr, clipes_te = listar_clipes("Train"), listar_clipes("Test")
    treino = [carregar_clipe(p) for p in clipes_tr]
    teste = [carregar_clipe(p) for p in clipes_te]
    y, masks = zip(*(carregar_rotulos(p, len(v)) for p, v in zip(clipes_te, teste)))
    dados = {
        "treino": treino, "teste": teste, "y_teste": list(y), "mascaras": list(masks),
        "nomes_treino": [p.name for p in clipes_tr], "nomes_teste": [p.name for p in clipes_te],
    }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    arr = {}
    for k, v in dados.items():
        a = np.empty(len(v), dtype=object)
        a[:] = v
        arr[k] = a
    np.savez(CACHE, **arr)
    return dados
