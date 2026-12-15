"""Offline check of the web interface, the accounts in front of it and safe scraping. Run: python test_app.py

Kept apart from smoke_test.py because loading Scrapy and Gradio in one process breaks Gradio.
"""
import json
import os
import re
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no network call from a test

from fastapi.testclient import TestClient  # noqa: E402

import app  # noqa: E402
import config
from modules import data_extraction

ALICE = SimpleNamespace(username="1")
BOB = SimpleNamespace(username="2")


def expect(error, function, *args):
    try:
        function(*args)
    except error:
        return
    raise AssertionError(f"{function.__name__}{args} should raise {error.__name__}")


class FakeIndexer:
    def __init__(self, message=""):
        self.knowledge_base = None
        self.requests = 0
        self.loads = 0
        self.message = message

    def request(self):
        self.requests += 1

    def load(self):
        self.loads += 1

    def status(self):
        return {"running": False, "queued": False, "progress": {}, "message": self.message,
                "version": None}


class FakeWorkspaces:
    def __init__(self, folder):
        self.folder = folder
        self.indexers = {}

    def indexer(self, user_id):
        return self.indexers.setdefault(user_id, FakeIndexer(f"message of user {user_id}"))

    def scraped_dir(self, user_id):
        return Path(self.folder, f"u{user_id}")

    def count(self, user_id):
        return self.indexers[user_id].requests if user_id in self.indexers else 0


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    seen = []

    def scrape(url, data, request=ALICE):
        fake = FakeWorkspaces(tmp)
        scraper = lambda u, data_dir=None: seen.append(data_dir) or data
        with patch.multiple(app, workspaces=fake, scrape_web_page=scraper,
                            change_llm_model=lambda model: None):
            messages = list(app.process_url(url, "llama3.2", request))
        return fake, messages[-1]

    # only a successful scrape asks for a new version, and only in the space of the logged-in user
    fake, message = scrape("https://example.com", {"title": "T", "text": "hello"})
    assert fake.count(1) == 1 and fake.count(2) == 0 and "hello" in message, message
    assert seen == [str(Path(tmp, "u1"))], seen
    assert str(Path(tmp, "u1")) in message, "the saved path is the user's own folder"
    assert scrape("https://example.com", {})[0].count(1) == 0
    assert scrape("  ", {"title": "T", "text": "x"})[0].count(1) == 0

    # without a logged-in user nothing is scraped and no space is touched
    seen.clear()
    nobody = FakeWorkspaces(tmp)
    with patch.multiple(app, workspaces=nobody, scrape_web_page=lambda u, data_dir=None: seen.append(u) or {},
                        change_llm_model=lambda model: None):
        for request in (SimpleNamespace(username=None), SimpleNamespace(username=""),
                        SimpleNamespace(username="../x")):
            expect(PermissionError, app.user_id, request)
            expect(PermissionError, lambda r=request: list(app.process_url("https://e.com", "m", r)))
            expect(PermissionError, app.reembed, "llama3.2", request)
            expect(PermissionError, app.load_index, request)
            expect(PermissionError, app.current_status, request)
            expect(PermissionError, app.chat, "question ?", "auto", [], request)
    assert not seen and not nobody.indexers

    # every function works in the space of its own user
    fake = FakeWorkspaces(tmp)
    with patch.multiple(app, workspaces=fake, change_llm_model=lambda model: None):
        app.reembed("llama3.2", ALICE)
        app.load_index(BOB)
        assert fake.count(1) == 1 and fake.count(2) == 0
        assert fake.indexers[2].loads == 1 and fake.indexers[1].loads == 0
        assert app.current_status(ALICE)[1] == "message of user 1"
        assert app.current_status(BOB)[1] == "message of user 2"

    # the model name comes from the page, so only the models offered are accepted (the model is global)
    changed, scraped = [], []
    fake = FakeWorkspaces(tmp)
    with patch.multiple(app, workspaces=fake, change_llm_model=changed.append,
                        scrape_web_page=lambda u, data_dir=None: scraped.append(u) or {"title": "T", "text": "x"}):
        assert "Unknown" in app.reembed("evil-model", ALICE)
        assert "Unknown" in list(app.process_url("https://e.com", "evil-model", ALICE))[-1]
        assert changed == [] and scraped == [] and fake.count(1) == 0
        app.reembed(config.LLM_MODEL_ID, ALICE)
        assert changed == [config.LLM_MODEL_ID] and fake.count(1) == 1

    # chat reads the index of the logged-in user only
    fake = FakeWorkspaces(tmp)
    fake.indexer(2).knowledge_base = SimpleNamespace(owner="bob")
    with patch.multiple(app, workspaces=fake, source_urls=lambda response: [],
                        answer_user_query=lambda kb, q, r: (f"answer for {kb.owner}", "vector")):
        history, box = app.chat("question ?", "auto", [], ALICE)
        assert "No index ready" in history[-1]["content"] and box == ""
        assert "message of user 1" in history[-1]["content"], "says why: loading, no index yet, ..."
        history, _ = app.chat("question ?", "auto", [], BOB)
        assert "answer for bob" in history[-1]["content"]

    # the status shown in the chat can hold error text from scraped pages: it must not render as Markdown or HTML
    fake = FakeWorkspaces(tmp)
    fake.indexers[1] = FakeIndexer("![x](http://evil.test/?q=secret) <img src=x>")
    with patch.object(app, "workspaces", fake):
        history, _ = app.chat("question ?", "auto", [], ALICE)
    assert "![" not in history[-1]["content"] and "<img" not in history[-1]["content"], history[-1]["content"]

    # after the login the saved index of that user loads in the background: the retrievers are ready
    # when the page opens, and nothing is embedded or built
    fake = FakeWorkspaces(tmp)
    with patch.object(app, "workspaces", fake):
        app.warm_up(2).join(10)
    assert list(fake.indexers) == [2] and fake.indexers[2].loads == 1 and fake.indexers[2].requests == 0

    # build progress shown in the page
    status = {"running": True, "queued": True, "version": "v1", "message": "building",
              "progress": {"chunking": ("done", "2 page(s)"), "model": ("failed", "<boom>")}}
    steps, message = app.render_status(status)
    assert "&lt;boom&gt;" in steps and "<boom>" not in steps, "error text must be escaped"
    assert "v1" in steps and "en attente d'une autre construction" in steps, steps
    assert steps.count("(terminé)") == 1 and steps.count("(échec)") == 1 and message == "building"
    assert "Aucune construction" in app.render_status({**status, "progress": {}, "queued": False})[0]

    # a failed re-scrape keeps the previous JSON; a good one replaces it
    URL = "https://example.com/page"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as pages, \
            patch.object(config, "SCRAPED_DATA_DIR", pages):
        saved = data_extraction.output_path(URL)
        saved.write_text('[{"url": "old"}]', encoding="utf-8")
        nothing = lambda command, **kwargs: SimpleNamespace(stderr="")
        with patch.object(data_extraction.subprocess, "run", nothing):
            assert data_extraction.scrape_web_page(URL) == {}
        assert json.loads(saved.read_text(encoding="utf-8")) == [{"url": "old"}]

        def spider(command, **kwargs):
            part = Path(str(saved.resolve()) + ".part")
            assert part.as_uri() + ":json" in command, command
            assert saved.exists(), "the old JSON must stay in place while scraping"
            part.write_text('[{"url": "new"}]', encoding="utf-8")
            return SimpleNamespace(stderr="")

        with patch.object(data_extraction.subprocess, "run", spider):
            assert data_extraction.scrape_web_page(URL) == {"url": "new"}
        assert json.loads(saved.read_text(encoding="utf-8")) == [{"url": "new"}]
        assert [p.name for p in Path(pages).iterdir()] == [saved.name]

        # the folder can be chosen: the user's own folder, not the default one
        own = Path(pages, "own")
        assert data_extraction.output_path(URL, str(own)).parent == own

        # a hostile URL cannot make the file leave the folder of its user (another account's folder)
        back = "\\"
        hostile = [
            "http://" + back.join(["..", "..", "u2", "scraped_data", "x"]) + "/",
            "http://a" + back + "b/", "http://a/../b", "http://[::1]/", "http://a%2f..%2fb/", "http:///",
            "http://" + "a" * 300 + ".com/", "http://[bad/",
        ]
        for url in hostile + [URL]:
            target = data_extraction.output_path(url, str(own))
            assert target.parent == own and target.resolve().is_relative_to(own.resolve()), (url, target)
            assert len(target.name) < 150, (url, target.name)
        assert data_extraction.output_path(URL, str(own)).name.startswith("example.com-"), "normal names unchanged"

    # the server starts without loading or building anything: the index loads when a user opens the page
    calls = []
    with patch.object(app, "create_app", lambda: "application"), \
            patch.object(app.uvicorn, "run", lambda application, **kwargs: calls.append((application, kwargs))):
        app.main()
    assert calls == [("application", {"host": "127.0.0.1", "port": 7860})], calls

    # the real app: login in front of Gradio, and Gradio handlers see who is logged in
    with patch.object(config, "DATA_DIR", str(Path(tmp, "data"))), patch.dict(os.environ):
        os.environ.pop("RAG_SECRET_KEY", None)
        web = app.create_app()
    stack = ExitStack()  # entering the client starts the app: Gradio's queue needs it
    browser = stack.enter_context(TestClient(web, follow_redirects=False))
    anonymous = TestClient(web, follow_redirects=False)
    assert browser.get("/app/").status_code == 303 and browser.get("/app/").headers["location"] == "/login"
    token = re.search(r'name="csrf" value="([^"]+)"', browser.get("/register").text).group(1)
    started = FakeWorkspaces(tmp)
    with patch.object(app, "workspaces", started):
        registered = browser.post("/register", data={"name": "alice", "password": "motdepasse1", "csrf": token})
        for _ in range(100):  # the load runs in a thread
            if 1 in started.indexers and started.indexers[1].loads:
                break
            time.sleep(0.05)
    assert registered.status_code == 303
    assert started.indexers[1].loads == 1 and started.indexers[1].requests == 0, "signing up loads the index"
    assert browser.get("/app/").status_code == 200
    assert browser.get("/app/config").status_code == 200, "the cookie of the parent app reaches Gradio"
    assert anonymous.get("/app/config").status_code == 303
    assert anonymous.post("/app/gradio_api/call/load_index", json={"data": []}).status_code == 401

    fake = FakeWorkspaces(tmp)
    with patch.object(app, "workspaces", fake):
        event = browser.post("/app/gradio_api/call/load_index", json={"data": []})
        assert event.status_code == 200, event.text
        result = browser.get(f"/app/gradio_api/call/load_index/{event.json()['event_id']}")
        assert "event: complete" in result.text, result.text
    assert list(fake.indexers) == [1] and fake.indexers[1].loads == 1, "Gradio gave the user id of alice"
    stack.close()

leak = app.plain_text("![x](http://evil.test/?q=secret) <img src=x>")
assert "![" not in leak and "<img" not in leak, leak
print("app ok")
