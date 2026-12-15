"""Offline check of accounts, sessions and login throttling. Run: python test_accounts.py"""
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import bcrypt

from modules.accounts import Accounts


def expect_error(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError(f"{function.__name__}{args} should raise ValueError")


with tempfile.TemporaryDirectory() as tmp:
    clock = [1000.0]
    accounts = Accounts(str(Path(tmp, "sub", "users.db")), clock=lambda: clock[0])

    uid = accounts.create_user("Alice", "motdepasse1")
    assert accounts.user_id("ALICE") == uid and accounts.user_id("nobody") is None
    assert accounts.verify("alice", "motdepasse1") == uid  # case ignored
    assert accounts.verify("alice", "faux") is None
    assert accounts.verify("inconnu", "motdepasse1") is None

    # names that are empty, too short or long, or could reach a path or look like another letter
    for bad in ["", "ab", "a" * 33, "../x", "a/b", "NUL ", "é", "a b", "a\\b", "alicе"]:
        expect_error(accounts.create_user, bad, "motdepasse1")
    expect_error(accounts.create_user, "ALICE", "motdepasse1")  # taken, case included
    # 5 characters; 74 bytes
    for bad in ["court", "é" * 37]:
        expect_error(accounts.create_user, "bob", bad)
    assert accounts.create_user("bob", "é" * 36)  # exactly 72 bytes
    assert accounts.verify("bob", "é" * 36)
    assert accounts.verify("bob", "é" * 40) is None  # too long to match: never an exception
    assert [p.name for p in Path(tmp).iterdir()] == ["sub"], "no stray folder"

    # lock after 5 failures, even for the right password
    for _ in range(5):
        assert accounts.verify("alice", "faux") is None
    assert accounts.verify("alice", "motdepasse1") is None
    assert accounts.verify("ALICE", "motdepasse1") is None  # same name, other case
    clock[0] += 301
    assert accounts.verify("alice", "motdepasse1") == uid
    for _ in range(4):  # a success wipes the failures
        accounts.verify("alice", "faux")
    assert accounts.verify("alice", "motdepasse1") == uid
    accounts.verify("alice", "faux")
    assert accounts.verify("alice", "motdepasse1") == uid

    # sessions
    token = accounts.open_session(uid)
    assert accounts.session_user(token) == uid
    other = accounts.open_session(uid)
    assert other != token
    accounts.close_session(token)
    assert accounts.session_user(token) is None, "a copied cookie must stop working"
    assert accounts.session_user(other) == uid
    assert accounts.session_user(None) is None and accounts.session_user("nope") is None
    accounts.close_session(None)  # no error
    clock[0] += 7 * 86400 + 1
    assert accounts.session_user(other) is None, "expired"

# parallel guesses cannot slip past the limit: an attempt is counted before the slow password check
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    accounts = Accounts(str(Path(tmp, "users.db")))
    accounts.create_user("carol", "motdepasse1")
    checked, real_check = [], bcrypt.checkpw

    def slow_check(password, hashed):
        checked.append(1)
        time.sleep(0.05)
        return real_check(password, hashed)

    with patch.object(bcrypt, "checkpw", slow_check):
        crowd = [threading.Thread(target=accounts.verify, args=("carol", "faux")) for _ in range(30)]
        for thread in crowd:
            thread.start()
        for thread in crowd:
            thread.join()
    assert len(checked) <= 5, f"{len(checked)} passwords were checked in parallel, the limit is 5"
    assert accounts.verify("carol", "motdepasse1") is None, "locked after the burst"

print("accounts ok")
