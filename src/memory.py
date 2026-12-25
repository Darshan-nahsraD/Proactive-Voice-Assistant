"""Private fact store. Each process caches normalized MiniLM embeddings in RAM."""

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

if __name__ != "__main__":
    from .nlp import sensitive


def _faiss_worker(count: int):
    """PyTorch and FAISS ship mutually incompatible OpenMP runtimes on macOS.

    Keep FAISS in a short-lived process. The pipe only carries float32 vectors,
    with the query last. No pickle, user text, or externally loaded index.
    """
    import faiss
    import numpy as np

    faiss.omp_set_num_threads(1)
    matrix = np.frombuffer(sys.stdin.buffer.read(), dtype=np.float32).reshape(-1, 384)
    index = faiss.IndexFlatIP(384)
    index.add(matrix[:-1])
    scores, ids = index.search(matrix[-1:], count)
    print(json.dumps(list(zip(scores[0].tolist(), ids[0].tolist())), allow_nan=False))


def _terms(text):
    aliases = {"college": "study", "university": "study", "school": "study",
               "favorite": "favourite", "studying": "study", "live": "home"}
    ignored = {"the", "where", "who", "what", "how", "when", "which", "was", "are", "you", "and"}
    return {aliases.get(w, w) for w in re.findall(r"\w{3,}", text.lower()) if w not in ignored}


class Memory:
    """The caller controls consent. Only JSON text is persisted; no index files are loaded."""

    def __init__(self, config: dict):
        self.path = Path(config.get("memory_path", "memory/facts.json"))
        self.light = config.get("light", False)
        self.count = min(10, max(1, int(config.get("retrieval_count", 3))))
        self.threshold = float(config.get("retrieval_threshold", 0.35))
        self._lock = threading.RLock()
        self._encoder = self._facts = None
        self._vectors = []

    def items(self) -> list[str]:
        with self._lock:
            if self._facts is None:
                data = json.loads(self.path.read_text("utf-8")) if self.path.exists() else []
                if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
                    raise ValueError("Invalid personal memory file. Expected a list of facts.")
                self._facts = [s for s in data if 0 < len(s) <= 500 and not sensitive(s)]
            return self._facts.copy()

    def add(self, text: str) -> bool:
        text = " ".join(text.split())
        if not text or len(text) > 500 or sensitive(text):
            return False
        with self._lock:
            facts = self.items()
            if any(s.rstrip(".!").casefold() == text.rstrip(".!").casefold() for s in facts):
                return False
            facts.append(text)
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            # Restrictive file permissions and same-directory atomic replace.
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent,
                                             delete=False) as temp:
                try:
                    json.dump(facts, temp, ensure_ascii=False, indent=2)
                    temp.flush()
                    os.fsync(temp.fileno())
                    os.replace(temp.name, self.path)
                finally:
                    Path(temp.name).unlink(missing_ok=True)
            self._facts = facts
            return True

    def clear(self):
        with self._lock:
            self.path.unlink(missing_ok=True)
            self._facts = []
            self._vectors.clear()

    def _embed(self, texts):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self._encoder is None:
            name = "sentence-transformers/all-MiniLM-L6-v2"
            self._tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True, trust_remote_code=False)
            self._encoder = AutoModel.from_pretrained(
                name, local_files_only=True, use_safetensors=True, trust_remote_code=False
            ).eval()
        encoded = self._tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            hidden = self._encoder(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)
            means = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            return torch.nn.functional.normalize(means, dim=1).contiguous().numpy()

    def search(self, query: str) -> list[str]:
        if not query.strip() or sensitive(query):
            return []
        with self._lock:
            facts = self.items()
            if not facts:
                return []
            if self.light:
                terms = _terms(query)
                ranks = sorted(((len(_terms(item) & terms), i) for i, item in enumerate(facts)), reverse=True)
                return [facts[i] for n, i in ranks[:self.count] if n]
            for start in range(len(self._vectors), len(facts), 16):
                self._vectors.extend(self._embed(facts[start:start + 16]))
            vectors = b"".join(self._vectors) + self._embed([query]).tobytes()
            result = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).resolve()), str(min(len(facts), self.count))],
                input=vectors, stdout=subprocess.PIPE, check=True, timeout=15,
            )
            return [facts[i] for score, i in json.loads(result.stdout) if i >= 0 and score >= self.threshold]


if __name__ == "__main__":
    _faiss_worker(int(sys.argv[1]))
