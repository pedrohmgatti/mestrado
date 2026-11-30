"""Baixa e extrai o UCSD Anomaly Detection Dataset (Ped1 + Ped2, ~740 MB).

Uso (a partir de mineracao_dados/atividade_2):  python etl/download_ucsd.py
Fonte oficial: http://www.svcl.ucsd.edu/projects/anomaly/
"""
import tarfile
import urllib.request
from pathlib import Path

URL = "http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def run_extraction(force: bool = False) -> Path:
    destino = RAW / "UCSD_Anomaly_Dataset.v1p2"
    if destino.exists() and not force:
        print(f"{destino} já existe; nada a fazer.")
        return destino
    RAW.mkdir(parents=True, exist_ok=True)
    arquivo = RAW / "UCSD_Anomaly_Dataset.tar.gz"
    if not arquivo.exists() or force:
        print(f"Baixando {URL} (~740 MB)...")
        urllib.request.urlretrieve(URL, arquivo)
    with tarfile.open(arquivo) as tar:
        tar.extractall(RAW, filter="data")
    print(f"Extraído em {destino}")
    return destino


if __name__ == "__main__":
    run_extraction()
