"""Offline check that each user has an isolated space. Run: python test_workspaces.py"""
import json
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

from modules.indexer import Indexer
from modules.retrievers import RETRIEVER_NAMES
from modules.workspaces import Workspaces


def write_pages(folder, user):
    folder.mkdir(parents=True, exist_ok=True)
    pages = [
        {
            "url": f"https://example.test/user{user}/page{number}",
            "title": f"Page {number} of user {user}",
            "description": "",
            "text": f"Le sujet {topic} de l'utilisateur {user}. " * 40,
        }
        for number, topic in enumerate(["chats", "abeilles"], start=1)
    ]
    (folder / "pages.json").write_text(json.dumps(pages), encoding="utf-8")


def snapshot(folder):
    return sorted(
        (str(p.relative_to(folder)), p.stat().st_size) for p in Path(folder).rglob("*") if p.is_file()
    )


embedding = MockEmbedding(embed_dim=8)
embedding.model_name = "mock"

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # Chroma keeps files open on Windows
    workspaces = Workspaces(tmp, lambda: embedding, lambda: MockLLM())
    assert workspaces.indexer(1) is workspaces.indexer(1)
    assert workspaces.indexer(1) is not workspaces.indexer(2)
    assert workspaces.scraped_dir(1).parts[-3:] == ("users", "u1", "scraped_data")
    assert workspaces.index_dir(2).parts[-3:] == ("users", "u2", "chroma_db")
    assert not Path(tmp, "users", "u3").exists(), "no folder until a user needs one"

    for user in (1, 2):
        write_pages(workspaces.scraped_dir(user), user)

    # builds of different users never overlap
    running, peak, guard = [0], [0], threading.Lock()
    original = Indexer._build

    def watched(self):
        with guard:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.2)
        try:
            original(self)
        finally:
            with guard:
                running[0] -= 1

    with patch.object(Indexer, "_build", watched):
        for user in (1, 2):
            workspaces.indexer(user).request()
        for user in (1, 2):
            assert workspaces.indexer(user).wait(300), f"build of user {user} did not finish"
    assert peak[0] == 1, f"{peak[0]} builds ran at the same time"

    # every retriever returns only the pages of its own user
    for user in (1, 2):
        knowledge_base = workspaces.indexer(user).knowledge_base
        assert knowledge_base is not None, workspaces.indexer(user).status()["message"]
        for name in RETRIEVER_NAMES:
            urls = {
                result.node.metadata["url"]
                for result in knowledge_base.retriever(name).retrieve("question sur le sujet")
            }
            assert urls, (user, name, "found nothing")
            assert all(f"/user{user}/" in url for url in urls), (user, name, urls)

    # rebuilding the space of user 1 does not touch the space of user 2
    before = snapshot(workspaces.index_dir(2))
    workspaces.indexer(1).request()
    assert workspaces.indexer(1).wait(300)
    assert snapshot(workspaces.index_dir(2)) == before

# while the saved index loads, the status says so (the chat shows it instead of "no index")
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    gate, entered = threading.Event(), threading.Event()

    def slow_model():
        entered.set()
        gate.wait(30)
        return embedding

    # with an active version the embedding model is the slow part, and the message must say "Loading"
    pages = Path(tmp, "built")
    write_pages(pages / "scraped_data", 1)
    from modules.data_processing import load_documents
    builder = Indexer(str(pages / "chroma_db"), lambda: load_documents(str(pages / "scraped_data")),
                      lambda: embedding, lambda: MockLLM())
    builder.request()
    assert builder.wait(300) and builder.knowledge_base is not None
    waiting = Indexer(str(pages / "chroma_db"), lambda: load_documents(str(pages / "scraped_data")),
                      slow_model, lambda: MockLLM())
    entered.clear()
    thread = threading.Thread(target=waiting.load)
    thread.start()
    assert entered.wait(30), "the load must reach the embedding model"
    assert "Loading" in waiting.status()["message"], waiting.status()["message"]
    gate.set()
    thread.join(120)
    assert waiting.knowledge_base is not None and "loaded" in waiting.status()["message"].lower()

# the command line works in the space of an existing account, chosen with --user
import sys

import config
import main
from modules.accounts import Accounts


class FakeIndexer:
    knowledge_base = "knowledge base of alice"

    def load(self):
        pass

    def request(self):
        calls.append("build")

    def wait(self, timeout=None):
        pass

    def status(self):
        return {"message": "ok"}


class FakeSpaces:
    def __init__(self, *args):
        pass

    def indexer(self, user_id):
        calls.append(("indexer", user_id))
        return FakeIndexer()

    def scraped_dir(self, user_id):
        return Path("pages", f"u{user_id}")


def run(*arguments):
    with patch.object(sys, "argv", ["main.py", *arguments]):
        main.main()


calls = []
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
    Accounts(str(Path(data, "users.db"))).create_user("alice", "motdepasse1")
    with patch.object(config, "DATA_DIR", data), patch.object(main, "Workspaces", FakeSpaces), \
            patch.object(main, "chatbot_interface", lambda kb, retriever: calls.append(("chat", kb))), \
            patch.object(main, "scrape_web_page", lambda url, data_dir: calls.append(("scrape", data_dir)) or {"t": 1}):
        for arguments in ([], ["--user", "nobody"], ["--user", "../x"]):
            try:
                run(*arguments)
            except SystemExit as stop:
                assert stop.code != 0, arguments
            else:
                raise AssertionError(f"main() must refuse {arguments}")
        assert calls == [] and not Path(data, "users").exists(), calls
        run("--user", "ALICE")
        assert calls == [("indexer", 1), ("chat", "knowledge base of alice")], calls
        calls.clear()
        run("--user", "alice", "--url", "https://example.com")
        assert calls[0] == ("scrape", str(Path("pages", "u1"))) and ("indexer", 1) in calls, calls

print("workspaces ok")
