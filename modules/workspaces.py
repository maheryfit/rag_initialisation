"""One space per user: own saved pages, own index versions, own indexer."""

import threading
from pathlib import Path
from typing import Callable, Dict

from modules.data_processing import load_documents
from modules.indexer import Indexer


class Workspaces:
    """Folders and indexers of all users.

    A folder name comes from the numeric user id, never from the name the user typed, so
    no name can reach another user's folder. Builds of all users run one at a time because
    they share one embedding model on the CPU.
    """

    def __init__(self, base: str, embed_model: Callable, llm: Callable):
        self._base = Path(base)
        self._embed_model = embed_model
        self._llm = llm
        self._indexers: Dict[int, Indexer] = {}
        self._lock = threading.Lock()
        self._build_lock = threading.Lock()

    def _folder(self, user_id: int) -> Path:
        return self._base / "users" / f"u{int(user_id)}"

    def scraped_dir(self, user_id: int) -> Path:
        return self._folder(user_id) / "scraped_data"

    def index_dir(self, user_id: int) -> Path:
        return self._folder(user_id) / "chroma_db"

    def indexer(self, user_id: int) -> Indexer:
        """The indexer of this user, created on first use."""
        with self._lock:
            if user_id not in self._indexers:
                pages = self.scraped_dir(user_id)
                pages.mkdir(parents=True, exist_ok=True)
                self.index_dir(user_id).mkdir(parents=True, exist_ok=True)
                self._indexers[user_id] = Indexer(
                    str(self.index_dir(user_id)),
                    lambda: load_documents(str(pages)),
                    self._embed_model,
                    self._llm,
                    build_lock=self._build_lock,
                )
            return self._indexers[user_id]
