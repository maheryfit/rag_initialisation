"""Login, sign-up and logout pages, and the session check in front of the Gradio app."""

import html
import logging
import os
import secrets
from pathlib import Path
from typing import Callable, Optional, Tuple

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware

from modules.accounts import SESSION_SECONDS, Accounts

logger = logging.getLogger(__name__)

APP_PATH = "/app"  # where app.py mounts Gradio
BAD_LOGIN = "Nom ou mot de passe incorrect"  # same text for an unknown name, a wrong password, a lock

PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:24rem;margin:4rem auto;padding:0 1rem}}
label{{display:block;margin-top:1rem}} input{{width:100%;padding:.5rem;box-sizing:border-box}}
button{{margin-top:1.5rem;padding:.6rem 1.2rem}} .error{{color:#b91c1c}}
</style></head><body><h1>{title}</h1>{body}</body></html>"""


def load_secret_key(data_dir: str) -> str:
    """Key that signs the cookies: RAG_SECRET_KEY, else a random one saved once in a file."""
    key = os.environ.get("RAG_SECRET_KEY")
    if key:
        return key
    path = Path(data_dir, "secret_key")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Written to a private temporary file, then linked into place: the link fails if another
        # start-up got there first, so every start-up reads the same complete key. The owner-only
        # mode is honoured on Linux and macOS; on Windows the folder's own permissions apply.
        temporary = path.with_name(f"secret_key.{secrets.token_hex(4)}.tmp")
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
            file.write(secrets.token_hex(32))
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        finally:
            temporary.unlink()
    return path.read_text(encoding="utf-8").strip()


def build_app(
    accounts: Accounts,
    secret_key: str,
    on_login: Optional[Callable[[int], None]] = None,
) -> Tuple[FastAPI, Callable[[Request], Optional[str]]]:
    """The FastAPI app with the account pages, and the function that tells who is logged in.

    ``on_login(user_id)`` runs after each successful login or sign-up, for example to start
    loading that user's index. If it fails, the login still succeeds.
    """
    app = FastAPI()

    def current_user(request: Request) -> Optional[str]:
        """The user id (as text) of the session cookie, or None."""
        user = accounts.session_user(request.session.get("sid"))
        return None if user is None else str(user)

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        path = request.url.path
        if (path == APP_PATH or path.startswith(APP_PATH + "/")) and current_user(request) is None:
            if request.method == "GET":
                return RedirectResponse("/login", status_code=303)
            return PlainTextResponse("Unauthorized", status_code=401)
        return await call_next(request)

    # added last, so that it is the outermost layer and the session exists for the check above
    app.add_middleware(
        SessionMiddleware, secret_key=secret_key, session_cookie="session",
        max_age=SESSION_SECONDS, same_site="lax", https_only=False,
    )

    def token(request: Request) -> str:
        return request.session.setdefault("csrf", secrets.token_urlsafe(16))

    def valid(request: Request, sent: str) -> bool:
        expected = request.session.get("csrf")
        # bytes: compare_digest refuses text with non-ASCII characters
        return bool(expected) and secrets.compare_digest(str(expected).encode(), sent.encode())

    def form_page(request: Request, title: str, action: str, button: str, error: str = "",
                  other: str = "") -> HTMLResponse:
        message = f'<p class="error" role="alert">{html.escape(error)}</p>' if error else ""
        body = (
            f'{message}<form method="post" action="{action}">'
            f'<input type="hidden" name="csrf" value="{html.escape(token(request))}">'
            '<label>Nom <input name="name" autocomplete="username" required></label>'
            '<label>Mot de passe <input name="password" type="password" '
            'autocomplete="current-password" required></label>'
            f'<button type="submit">{button}</button></form>{other}'
        )
        return HTMLResponse(PAGE.format(title=title, body=body))

    def start_session(request: Request, user_id: int, name: str) -> RedirectResponse:
        accounts.close_session(request.session.get("sid"))
        request.session.clear()  # a new session after login, never the one that was there before
        request.session.update(sid=accounts.open_session(user_id), csrf=secrets.token_urlsafe(16), name=name)
        if on_login:
            try:
                on_login(user_id)
            except Exception:
                logger.exception("on_login failed for user %s", user_id)
        return RedirectResponse(APP_PATH, status_code=303)

    @app.get("/")
    def home(request: Request):
        return RedirectResponse(APP_PATH if current_user(request) else "/login", status_code=303)

    @app.get("/login")
    def login_page(request: Request):
        return form_page(request, "Connexion", "/login", "Se connecter",
                         other='<p><a href="/register">Créer un compte</a></p>')

    @app.post("/login")
    def login(request: Request, name: str = Form(""), password: str = Form(""), csrf: str = Form("")):
        if not valid(request, csrf):
            return PlainTextResponse("Formulaire invalide, rechargez la page.", status_code=403)
        user_id = accounts.verify(name, password)
        if user_id is None:
            return form_page(request, "Connexion", "/login", "Se connecter", error=BAD_LOGIN,
                             other='<p><a href="/register">Créer un compte</a></p>')
        return start_session(request, user_id, name)

    @app.get("/register")
    def register_page(request: Request):
        return form_page(request, "Créer un compte", "/register", "Créer le compte",
                         other='<p><a href="/login">Déjà un compte ?</a></p>')

    @app.post("/register")
    def register(request: Request, name: str = Form(""), password: str = Form(""), csrf: str = Form("")):
        if not valid(request, csrf):
            return PlainTextResponse("Formulaire invalide, rechargez la page.", status_code=403)
        try:
            user_id = accounts.create_user(name, password)
        except ValueError as error:
            return form_page(request, "Créer un compte", "/register", "Créer le compte",
                             error=str(error), other='<p><a href="/login">Déjà un compte ?</a></p>')
        return start_session(request, user_id, name)

    @app.get("/account")
    def account(request: Request):
        if current_user(request) is None:
            return RedirectResponse("/login", status_code=303)
        name = html.escape(str(request.session.get("name", "")))
        body = (
            f"<p>Connecté : <strong>{name}</strong></p>"
            f'<p><a href="{APP_PATH}/">Retour à l’application</a></p>'
            '<form method="post" action="/logout">'
            f'<input type="hidden" name="csrf" value="{html.escape(token(request))}">'
            '<button type="submit">Se déconnecter</button></form>'
        )
        return HTMLResponse(PAGE.format(title="Compte", body=body))

    @app.post("/logout")
    def logout(request: Request, csrf: str = Form("")):
        if not valid(request, csrf):
            return PlainTextResponse("Formulaire invalide, rechargez la page.", status_code=403)
        accounts.close_session(request.session.get("sid"))
        request.session.clear()
        return RedirectResponse("/login", status_code=303)

    return app, current_user
