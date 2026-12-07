"""Carregamento dos subconjuntos UCSD Ped1 e Ped2 (frames, rótulos por frame e máscaras)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "UCSD_Anomaly_Dataset.v1p2"
PED1 = RAW / "UCSDped1"
PED2 = RAW / "UCSDped2"
CACHE_DIR = ROOT / "data" / "processed"
CACHE = CACHE_DIR / "ped2_frames.npz"  # mantido para compatibilidade

H, W = 240, 360  # resolução original do Ped2

SUBSETS = {
    "ped1": {"dir": PED1, "nome": "UCSDped1", "shape": (158, 238), "cache": CACHE_DIR / "ped1_frames.npz"},
    "ped2": {"dir": PED2, "nome": "UCSDped2", "shape": (240, 360), "cache": CACHE_DIR / "ped2_frames.npz"},
}


def _resolver_subset(subset: str) -> dict:
    chave = subset.lower().replace("ucsd", "")
    if chave not in SUBSETS:
        raise ValueError(f"Subset inválido: {subset!r}. Use 'ped1' ou 'ped2'.")
    return SUBSETS[chave]


def _imagens(pasta: Path, ext: tuple[str, ...]) -> list[Path]:
    # ignora arquivos ocultos do macOS (._001.tif) presentes no tar original
    return sorted(p for p in pasta.iterdir()
                  if p.suffix.lower() in ext and not p.name.startswith("."))


def listar_clipes(split: str, subset: str = "ped2") -> list[Path]:
    """split = 'Train' ou 'Test'. Retorna as pastas TrainXXX / TestXXX (sem as *_gt)."""
    base = _resolver_subset(subset)["dir"] / split
    padrao = re.compile(rf"^{split}\d{{3}}$")
    return sorted(p for p in base.iterdir() if p.is_dir() and padrao.match(p.name))


def _decodificar_packbits_tiff(path: Path) -> np.ndarray:
    """Fallback para TIFF PackBits com strip truncado (ex.: UCSDped1/Test/Test017/142.tif)."""
    im = Image.open(path)
    w, h = im.size
    offsets = im.tag_v2[273]
    counts = im.tag_v2[279]
    rows_per_strip = im.tag_v2[278]
    raw = path.read_bytes()
    out = bytearray()
    for i, (off, cnt) in enumerate(zip(offsets, counts)):
        esperado = min(rows_per_strip, h - i * rows_per_strip) * w
        data = raw[off:off + cnt]
        buf = bytearray()
        j = 0
        while j < len(data) and len(buf) < esperado:
            n = data[j]
            j += 1
            if n < 128:
                buf.extend(data[j:j + n + 1])
                j += n + 1
            elif n > 128 and j < len(data):
                buf.extend(bytes([data[j]]) * (257 - n))
                j += 1
        if len(buf) < esperado:
            buf.extend(bytes(esperado - len(buf)))
        out.extend(buf[:esperado])
    return np.frombuffer(bytes(out), dtype=np.uint8).reshape(h, w)


def _ler_imagem_cinza(path: Path) -> np.ndarray:
    try:
        return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    except OSError:
        return _decodificar_packbits_tiff(path)


def carregar_clipe(pasta: Path) -> np.ndarray:
    """Frames de um clipe como uint8 (T, H, W), tons de cinza."""
    frames = [_ler_imagem_cinza(f) for f in _imagens(pasta, (".tif",))]
    return np.stack(frames).astype(np.uint8)


def carregar_frame(subset: str, split: str, clipe: str, frame_idx: int,
                   com_mascara: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """Carrega um único frame (0-indexado) de `UCSDped1` ou `UCSDped2` e, opcionalmente, sua máscara."""
    pasta = _resolver_subset(subset)["dir"] / split / clipe
    arquivos = _imagens(pasta, (".tif",))
    frame = _ler_imagem_cinza(arquivos[frame_idx])
    mascara = None
    if com_mascara:
        pasta_gt = pasta.with_name(pasta.name + "_gt")
        if pasta_gt.exists():
            arqs_gt = _imagens(pasta_gt, (".bmp", ".png", ".tif"))
            mascara = _ler_imagem_cinza(arqs_gt[frame_idx]) > 0
    return frame, mascara


def intervalos_oficiais(subset: str = "ped2") -> list[list[tuple[int, int]]]:
    """Intervalos anômalos por vídeo de teste (1-indexados, inclusivos) do UCSDped{1,2}.m.

    Cada linha `TestVideoFile{end+1}.gt_frame = [a:b, c:d];` pode conter um ou mais
    intervalos (no Ped1, 4 vídeos possuem dois trechos anômalos disjuntos).
    """
    info = _resolver_subset(subset)
    texto = (info["dir"] / "Test" / f"{info['nome']}.m").read_text()
    blocos = re.findall(r"gt_frame\s*=\s*\[([^\]]+)\]", texto)
    return [[(int(a), int(b)) for a, b in re.findall(r"(\d+)\s*:\s*(\d+)", bloco)] for bloco in blocos]


def carregar_rotulos(pasta_teste: Path, n_frames: int, subset: str = "ped2") -> tuple[np.ndarray, np.ndarray | None]:
    """Rótulo por frame (1 = anômalo), dos intervalos oficiais do UCSDped{1,2}.m, e as
    máscaras por pixel da pasta *_gt (quando disponíveis)."""
    intervalos = intervalos_oficiais(subset)[int(pasta_teste.name[-3:]) - 1]
    y = np.zeros(n_frames, dtype=np.int8)
    for a, b in intervalos:
        y[a - 1:b] = 1
    pasta_gt = pasta_teste.with_name(pasta_teste.name + "_gt")
    mascaras = None
    if pasta_gt.exists():
        mascaras = np.stack([np.asarray(Image.open(f).convert("L")) > 0
                             for f in _imagens(pasta_gt, (".bmp", ".png", ".tif"))])
        assert len(mascaras) == n_frames, (pasta_gt, len(mascaras), n_frames)
    return y, mascaras


def carregar_subset(subset: str, usar_cache: bool = True) -> dict:
    """Carrega treino e teste de `ped1` ou `ped2`, com cache em data/processed/.

    Retorna dict com listas: treino, teste (uint8 T×H×W), y_teste (int8 T),
    mascaras (bool T×H×W ou None) e os nomes dos clipes.
    """
    info = _resolver_subset(subset)
    cache_path = info["cache"]
    if usar_cache and cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        return {k: list(z[k]) for k in z.files}

    clipes_tr, clipes_te = listar_clipes("Train", subset), listar_clipes("Test", subset)
    treino = [carregar_clipe(p) for p in clipes_tr]
    teste = [carregar_clipe(p) for p in clipes_te]
    y, masks = zip(*(carregar_rotulos(p, len(v), subset) for p, v in zip(clipes_te, teste)))
    dados = {
        "treino": treino, "teste": teste, "y_teste": list(y), "mascaras": list(masks),
        "nomes_treino": [p.name for p in clipes_tr], "nomes_teste": [p.name for p in clipes_te],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    arr = {}
    for k, v in dados.items():
        a = np.empty(len(v), dtype=object)
        a[:] = v
        arr[k] = a
    np.savez(cache_path, **arr)
    return dados


def carregar_ped1(usar_cache: bool = True) -> dict:
    """Carrega treino e teste do UCSD Ped1."""
    return carregar_subset("ped1", usar_cache=usar_cache)


def carregar_ped2(usar_cache: bool = True) -> dict:
    """Carrega treino e teste do UCSD Ped2."""
    return carregar_subset("ped2", usar_cache=usar_cache)
