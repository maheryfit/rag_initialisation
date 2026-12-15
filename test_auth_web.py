"""Offline check of the login pages. Run: python test_auth_web.py"""
import os
import re
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

from fastapi import Request
from fastapi.testclient import TestClient

from modules.accounts import Accounts
from modules.auth_web import build_app, load_secret_key

BAD_LOGIN = "Nom ou mot de passe incorrect"


def csrf(page):
    return re.search(r'name="csrf" value="([^"]+)"', page).group(1)


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    accounts = Accounts(str(Path(tmp, "users.db")))
    logins = []
    app, current_user = build_app(accounts, "test-secret-key", on_login=logins.append)

    @app.get("/app/ping")
    def ping(request: Request):
        return {"user": current_user(request)}

    def new_client():
        return TestClient(app, follow_redirects=False)

    client = new_client()

    # not logged in: everything goes to the login page
    assert client.get("/").status_code == 303 and client.get("/").headers["location"] == "/login"
    assert client.get("/app/ping").status_code == 303
    assert client.get("/app/ping").headers["location"] == "/login"
    assert client.post("/app/anything").status_code == 401
    assert client.get("/account").status_code == 303

    # sign up: the CSRF token is required, and the name goes through the same checks as accounts
    token = csrf(client.get("/register").text)
    form = {"name": "alice", "password": "motdepasse1"}
    assert client.post("/register", data=form).status_code == 403
    assert client.post("/register", data={**form, "csrf": "wrong"}).status_code == 403
    refused = client.post("/register", data={"name": "../x", "password": "motdepasse1", "csrf": token})
    assert refused.status_code == 200 and "3 à 32" in refused.text and accounts.user_id("../x") is None
    created = client.post("/register", data={**form, "csrf": token})
    assert created.status_code == 303 and created.headers["location"] == "/app"
    uid = accounts.user_id("alice")
    assert logins == [uid], "signing up starts the loading of the index of this user"
    assert client.get("/app/ping").json() == {"user": str(uid)}
    assert client.get("/").headers["location"] == "/app"
    again = new_client().post("/register", data={**form, "csrf": csrf(new_client().get("/register").text)})
    assert again.status_code == 403, "a token from another session must not work"

    # a session cookie copied now must stop working after logout
    stolen = client.cookies.get("session")
    account_page = client.get("/account")
    assert account_page.status_code == 200 and "alice" in account_page.text
    assert client.post("/logout", data={}).status_code == 403
    assert client.get("/app/ping").json() == {"user": str(uid)}, "no CSRF token, so still logged in"
    out = client.post("/logout", data={"csrf": csrf(account_page.text)})
    assert out.status_code == 303 and out.headers["location"] == "/login"
    assert client.get("/app/ping").status_code == 303
    replay = new_client()
    replay.cookies.set("session", stolen)
    assert replay.get("/app/ping").status_code == 303, "old cookie replayed after logout"

    # login: same answer for a wrong password and for an unknown name
    page_token = csrf(client.get("/login").text)
    wrong = client.post("/login", data={"name": "alice", "password": "faux", "csrf": page_token})
    unknown = client.post("/login", data={"name": "nobody", "password": "faux", "csrf": page_token})
    assert wrong.status_code == unknown.status_code == 200
    assert BAD_LOGIN in wrong.text and wrong.text == unknown.text
    assert client.post("/login", data={"name": "alice", "password": "motdepasse1"}).status_code == 403
    ok = client.post("/login", data={"name": "ALICE", "password": "motdepasse1", "csrf": page_token})
    assert ok.status_code == 303 and client.get("/app/ping").json() == {"user": str(uid)}
    assert logins == [uid, uid], "a failed login starts nothing, a good one does"

    # a failing start-up task never prevents the login
    def broken(user_id):
        raise RuntimeError("boom")

    fragile, _ = build_app(accounts, "another-key", on_login=broken)
    other = TestClient(fragile, follow_redirects=False)
    other_token = csrf(other.get("/login").text)
    assert other.post("/login", data={"name": "alice", "password": "motdepasse1",
                                      "csrf": other_token}).status_code == 303

    # a tampered cookie is refused
    cookie = client.cookies.get("session")
    forged = new_client()
    forged.cookies.set("session", cookie[:-1] + ("A" if cookie[-1] != "A" else "B"))
    assert forged.get("/app/ping").status_code == 303

    # five wrong passwords lock the name, even for the right password
    locked = new_client()
    locked_token = csrf(locked.get("/login").text)
    odd = locked.post("/login", data={"name": "alice", "password": "faux", "csrf": "é"})
    assert odd.status_code == 403, "a non-ASCII token is refused, not a server error"
    for _ in range(5):
        locked.post("/login", data={"name": "alice", "password": "faux", "csrf": locked_token})
    refused = locked.post("/login", data={"name": "alice", "password": "motdepasse1", "csrf": locked_token})
    assert refused.status_code == 200 and BAD_LOGIN in refused.text

    # the secret key: environment first, then a file that stays the same
    with patch.dict(os.environ, {"RAG_SECRET_KEY": "from-environment"}):
        assert load_secret_key(tmp) == "from-environment"
    with patch.dict(os.environ):
        os.environ.pop("RAG_SECRET_KEY", None)
        first = load_secret_key(str(Path(tmp, "keys")))
        assert len(first) >= 32 and load_secret_key(str(Path(tmp, "keys"))) == first
        # several servers started at once must all end up with the same key, and leave no temporary file
        keys, crowd = [], [threading.Thread(target=lambda: keys.append(load_secret_key(str(Path(tmp, "race")))))
                           for _ in range(12)]
        for thread in crowd:
            thread.start()
        for thread in crowd:
            thread.join()
        assert len(keys) == 12 and len(set(keys)) == 1 and len(keys[0]) >= 32, set(keys)
        assert [p.name for p in Path(tmp, "race").iterdir()] == ["secret_key"]
        if os.name == "posix":
            assert Path(tmp, "race", "secret_key").stat().st_mode & 0o077 == 0, "owner-only key file"

print("auth web ok")
