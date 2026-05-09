from pathlib import Path
import re
from typing import List, Tuple

import pandas as pd


def load_documents(source_path: str) -> Tuple[List[str], List[str]]:
    """Load documents from a CSV file or a directory of raw text files."""
    path = Path(source_path)

    if path.is_file():
        if path.suffix.lower() == ".csv":
            return _load_from_csv(path)
        if path.suffix.lower() == ".txt":
            text = path.read_text(encoding="latin1", errors="ignore")
            return [text], [path.stem]
        raise ValueError(f"Unsupported file type: {path.suffix}")

    if path.is_dir():
        documents: List[str] = []
        labels: List[str] = []
        for txt_file in sorted(path.rglob("*.txt")):
            if txt_file.name == "list.csv":
                continue

            text = txt_file.read_text(encoding="latin1", errors="ignore")
            segments = re.split(r"(?m)^(?=From: )", text)
            segments = [segment.strip() for segment in segments if segment.strip()]

            if not segments:
                continue

            category = txt_file.parent.name if txt_file.parent != path else txt_file.stem
            for segment in segments:
                documents.append(segment)
                labels.append(category)

        return documents, labels

    raise FileNotFoundError(f"Source path not found: {source_path}")


def _load_from_csv(path: Path) -> Tuple[List[str], List[str]]:
    df = pd.read_csv(path)
    docs = df["text"].astype(str).tolist()
    labels = df["category"].astype(str).tolist() if "category" in df.columns else ["unknown"] * len(df)
    return docs, labels
