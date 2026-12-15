# Comptes utilisateurs et espaces isolés — plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Une page de connexion avec mots de passe, et un espace isolé par utilisateur pour ses pages, ses index et son chat.

**Architecture:** `modules/accounts.py` (utilisateurs et sessions dans SQLite), `modules/workspaces.py` (un `Indexer` par utilisateur, dossiers dérivés de l'identifiant numérique), `modules/auth_web.py` (application FastAPI : `/login`, `/register`, `/logout`, redirection), `app.py` monte Gradio sur `/app` avec `auth_dependency`.

**Tech Stack:** Python 3.14.7, Gradio 6.32.0, FastAPI 0.165, Starlette 1.10, `bcrypt` 5.0, `itsdangerous` (à installer), `python-multipart` (installé), `sqlite3`, `uvicorn`.

**Spec:** `docs/superpowers/specs/2026-12-15-user-accounts-design.md`

## Global Constraints

- Nom d'utilisateur : 3 à 32 caractères parmi `A-Z a-z 0-9 _ . -`, unique sans tenir compte de la casse.
- Mot de passe : 8 caractères au moins, 72 octets UTF-8 au plus (refusé au-delà, jamais tronqué).
- Dossiers d'un utilisateur : `data/users/u<id>/scraped_data/` et `data/users/u<id>/chroma_db/`, avec `<id>` numérique. Le nom saisi n'entre jamais dans un chemin.
- 5 échecs de connexion par nom en 5 minutes, puis refus pendant 5 minutes. Erreur toujours « Nom ou mot de passe incorrect ».
- Cookie : `HttpOnly`, `SameSite=Lax`, 7 jours, ne contient qu'un jeton aléatoire. Formulaires avec jeton CSRF.
- Écoute sur `127.0.0.1:7860`. Le démarrage du serveur ne vectorise rien et ne construit rien.
- Les tests existants (`smoke_test.py`, `test_indexing.py`, `test_app.py`) restent verts, sauf les trois contrôles de `test_indexing.py` déjà connus comme échouant (`check_damaged_version_is_repaired`, `check_old_versions_are_deleted`, `check_summaries_follow_the_llm`), qui ne font pas partie de ce plan.
- Pas de commit sans demande de l'utilisateur.

## Review Focus

1. Noms `../x`, `a/b`, `NUL`, vide, 33 caractères, lettres accentuées ou homoglyphes : refusés à l'inscription, aucun dossier créé (Task 1).
2. Cookie copié avant la déconnexion et rejoué après : refusé (Task 1 et 3).
3. `POST /login`, `/register`, `/logout` sans jeton CSRF, ou avec celui d'une autre session : refusés (Task 3).
4. Bon mot de passe pendant un blocage : refusé aussi ; mot de passe de 73 octets ou fait de caractères non ASCII : refusé ou accepté correctement, jamais d'exception (Task 1).
5. Deux utilisateurs connectés en même temps : statuts de construction, pages et résultats de chat séparés ; un appel à Gradio sans identité ne touche aucun espace (Task 2 et 4).

---

### Task 1: Comptes et sessions

**Files:**
- Create: `modules/accounts.py`, `test_accounts.py`
- Modify: `config.py` (ajouter `DATA_DIR`), `.gitignore` (ajouter `data/`), `requirements.txt` (terminer la dernière ligne par un retour à la ligne puis ajouter `bcrypt`, `itsdangerous`, `python-multipart`)

**Interfaces:**
- Produces: `config.DATA_DIR: str` = dossier `data` à côté de `config.py` (chemin absolu). Dans `modules/accounts.py` : `class Accounts(db_path: str, clock: Callable[[], float] = time.time)` avec
  - `create_user(name: str, password: str) -> int` (lève `ValueError(message)` si nom ou mot de passe invalide, ou nom déjà pris)
  - `verify(name: str, password: str) -> Optional[int]` (`None` si inconnu, mauvais mot de passe ou bloqué)
  - `user_id(name: str) -> Optional[int]`
  - `open_session(user_id: int) -> str`, `session_user(token: Optional[str]) -> Optional[int]`, `close_session(token: Optional[str]) -> None`

- [ ] **Step 1: Écrire `test_accounts.py`** (script `assert`, comme les autres tests ; base dans un dossier temporaire ; horloge factice `clock = [0.0]` passée à `Accounts`)

Assertions :
```python
uid = accounts.create_user("Alice", "motdepasse1")
assert accounts.verify("alice", "motdepasse1") == uid          # casse ignorée
assert accounts.verify("alice", "faux") is None
assert accounts.verify("inconnu", "motdepasse1") is None
for bad in ["", "ab", "a" * 33, "../x", "a/b", "NUL ", "é", "a b"]:
    expect_error(accounts.create_user, bad, "motdepasse1")     # ValueError
expect_error(accounts.create_user, "ALICE", "motdepasse1")     # déjà pris, casse comprise
for bad in ["court", "é" * 37]:                                # 5 caractères ; 74 octets
    expect_error(accounts.create_user, "bob", bad)
assert accounts.create_user("bob", "é" * 36)                   # 72 octets acceptés
# blocage
for _ in range(5): assert accounts.verify("alice", "faux") is None
assert accounts.verify("alice", "motdepasse1") is None         # bon mot de passe refusé pendant le blocage
clock[0] += 301
assert accounts.verify("alice", "motdepasse1") == uid
# sessions
token = accounts.open_session(uid)
assert accounts.session_user(token) == uid
accounts.close_session(token)
assert accounts.session_user(token) is None                    # cookie rejoué
token = accounts.open_session(uid); clock[0] += 7 * 86400 + 1
assert accounts.session_user(token) is None and accounts.session_user(None) is None
```
`expect_error(function, *args)` : appelle et vérifie `ValueError`.

- [ ] **Step 2: Lancer `.venv/Scripts/python test_accounts.py`** — attendu : échec à l'import (`modules.accounts` absent)
- [ ] **Step 3: Implémenter `modules/accounts.py`** — SQLite (`sqlite3`, une connexion par appel), tables `users(id INTEGER PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE, password_hash BLOB, created REAL)` et `sessions(token TEXT PRIMARY KEY, user_id INTEGER, expires REAL)` créées à l'ouverture, dossier du fichier créé au besoin. Noms validés par `re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", name)`. `bcrypt.hashpw`/`checkpw` ; un faux hash calculé une fois à l'import est comparé quand le nom est inconnu. Échecs gardés en mémoire (`dict` nom minuscule → liste d'horodatages, verrou `threading.Lock`) : bloqué si 5 échecs dans les 300 dernières secondes ; un succès efface la liste. Jetons : `secrets.token_urlsafe(32)`, durée 7 jours, lignes expirées supprimées à chaque `open_session`.
- [ ] **Step 4: Ajouter `DATA_DIR` à `config.py`, `data/` à `.gitignore`, les trois paquets à `requirements.txt`**
- [ ] **Step 5: Relancer `test_accounts.py`** — attendu : `accounts ok`

### Task 2: Espaces utilisateur

**Files:**
- Create: `modules/workspaces.py`, `test_workspaces.py`
- Modify: `modules/data_extraction.py` (`output_path`, `scrape_web_page`), `modules/indexer.py` (`Indexer.__init__`, `_run`)

**Interfaces:**
- Consumes: `Indexer(root, load_pages, embed_model, llm)` (existant), `load_documents(data_dir)` (existant), `config.DATA_DIR` (Task 1).
- Produces:
  - `output_path(url: str, data_dir: Optional[str] = None) -> Path` et `scrape_web_page(url: str, data_dir: Optional[str] = None) -> Dict[str, Any]` : sans `data_dir`, comportement actuel (`config.SCRAPED_DATA_DIR`).
  - `Indexer(..., build_lock: Optional[threading.Lock] = None)` : un verrou partagé fait passer les constructions l'une après l'autre ; sans lui, comportement actuel.
  - `class Workspaces(base: str, embed_model: Callable, llm: Callable)` avec `scraped_dir(user_id: int) -> Path`, `index_dir(user_id: int) -> Path`, `indexer(user_id: int) -> Indexer` (créé une fois par utilisateur, sous verrou ; `load_pages` = `load_documents(str(scraped_dir))`, un seul `build_lock` pour tous).

- [ ] **Step 1: Écrire `test_workspaces.py`** (modèles factices `MockEmbedding(embed_dim=8)` avec `model_name`, `MockLLM`, pages écrites en JSON dans `scraped_dir(1)` et `scraped_dir(2)` sur deux sujets différents, URL `https://example.test/user1/...` et `.../user2/...`)

Assertions :
```python
assert workspaces.indexer(1) is workspaces.indexer(1) and workspaces.indexer(1) is not workspaces.indexer(2)
assert workspaces.scraped_dir(1).parts[-3:] == ("users", "u1", "scraped_data")
for uid in (1, 2):
    workspaces.indexer(uid).request()
for uid in (1, 2):
    assert workspaces.indexer(uid).wait(120)
for uid in (1, 2):
    kb = workspaces.indexer(uid).knowledge_base
    for name in RETRIEVER_NAMES:                              # six retrievers
        urls = {n.node.metadata["url"] for n in kb.retriever(name).retrieve("question sur le sujet")}
        assert urls and all(f"/user{uid}/" in u for u in urls), (uid, name, urls)
# reconstruire l'espace 1 ne touche pas l'espace 2
before = snapshot(workspaces.index_dir(2))                    # liste triée (chemin, taille)
workspaces.indexer(1).request(); workspaces.indexer(1).wait(120)
assert snapshot(workspaces.index_dir(2)) == before
# les constructions ne se chevauchent pas : un load_pages factice compte les constructions simultanées ; maximum 1
```
- [ ] **Step 2: Lancer `.venv/Scripts/python test_workspaces.py`** — attendu : échec (module absent)
- [ ] **Step 3: Ajouter `data_dir` à `output_path` et `scrape_web_page`** (valeur par défaut `config.SCRAPED_DATA_DIR`) ; le fichier `.part` suit le dossier
- [ ] **Step 4: Ajouter `build_lock` à `Indexer`** : dans `_run`, appeler `self._build()` dans `with self._build_lock:` (un `threading.Lock()` propre à l'instance par défaut)
- [ ] **Step 5: Implémenter `modules/workspaces.py`**
- [ ] **Step 6: Lancer `test_workspaces.py`, `test_indexing.py`, `smoke_test.py`, `test_app.py`** — attendu : `workspaces ok` ; les trois autres comme avant (voir Global Constraints pour les trois contrôles connus)

### Task 3: Pages de connexion (FastAPI)

**Files:**
- Create: `modules/auth_web.py`, `test_auth_web.py`

**Interfaces:**
- Consumes: `Accounts` (Task 1).
- Produces: `build_app(accounts: Accounts, secret_key: str) -> tuple[FastAPI, Callable[[Request], Optional[str]]]` ; le second élément est `current_user(request)`, qui renvoie `str(user_id)` ou `None` à partir du cookie. `load_secret_key(data_dir: str) -> str` (variable `RAG_SECRET_KEY`, sinon fichier `<data_dir>/secret_key` créé une fois avec `secrets.token_hex(32)`). Routes : `GET/POST /login`, `GET/POST /register`, `POST /logout`, `GET /` (303 vers `/app` si connecté, sinon `/login`). Toute requête GET vers un chemin commençant par `/app` sans session est redirigée (303) vers `/login` ; les autres méthodes reçoivent 401.

- [ ] **Step 1: Installer `itsdangerous`** : `.venv/Scripts/python -m pip install itsdangerous`
- [ ] **Step 2: Écrire `test_auth_web.py`** avec `fastapi.testclient.TestClient` (`follow_redirects=False`), en ajoutant sur l'application de test une route `GET /app/ping` qui renvoie `current_user(request)`, et un formulaire de déconnexion lisible depuis une page connectée (le jeton CSRF vient d'une page connectée)

Assertions :
```python
assert client.get("/").status_code == 303 and client.get("/").headers["location"] == "/login"
assert client.get("/app/ping").status_code == 303
token = csrf(client.get("/register").text)                    # champ caché "csrf"
assert client.post("/register", data={"name": "alice", "password": "motdepasse1"}).status_code == 403  # sans CSRF
r = client.post("/register", data={"name": "alice", "password": "motdepasse1", "csrf": token})
assert r.status_code == 303                                   # inscrit et connecté
assert "1" in client.get("/app/ping").text                    # identifiant de alice
old_cookie = client.cookies.get("session")
assert client.post("/logout", data={}).status_code == 403     # CSRF obligatoire
client.post("/logout", data={"csrf": csrf_from_logged_in_page})
other = TestClient(app, follow_redirects=False); other.cookies.set("session", old_cookie)
assert other.get("/app/ping").status_code == 303              # ancien cookie rejoué refusé
bad = client.post("/login", data={"name": "alice", "password": "faux", "csrf": t})
unknown = client.post("/login", data={"name": "nobody", "password": "faux", "csrf": t})
assert bad.status_code == unknown.status_code == 200 and "Nom ou mot de passe incorrect" in bad.text and bad.text == unknown.text
# jeton CSRF d'une autre session refusé (403)
# cookie dont le dernier caractère est changé : GET /app/ping redirige (303)
# inscription avec nom « ../x » : 200 avec message, aucun compte créé
# POST /app/anything sans session : 401
# load_secret_key : même clé relue depuis le fichier ; RAG_SECRET_KEY prioritaire
```
- [ ] **Step 3: Lancer `test_auth_web.py`** — attendu : échec (module absent)
- [ ] **Step 4: Implémenter `modules/auth_web.py`** — `SessionMiddleware` (`session_cookie="session"`, `max_age=7 * 86400`, `same_site="lax"`, `https_only=False`), ajouté **après** le middleware HTTP de redirection pour qu'il soit le plus extérieur. Session : `{"sid": token, "csrf": token}`. À la connexion ou à l'inscription : `request.session.clear()`, nouveau `sid` (`accounts.open_session`), nouveau `csrf`. Déconnexion : `accounts.close_session`, `session.clear()`. Comparaison CSRF avec `secrets.compare_digest`. Formulaires en HTML simple, tout texte inséré est échappé par `html.escape`. Message d'inscription : le texte de la `ValueError`.
- [ ] **Step 5: Lancer `test_auth_web.py`** — attendu : `auth web ok`

### Task 4: Interface Gradio par utilisateur

**Files:**
- Modify: `app.py`, `test_app.py`

**Interfaces:**
- Consumes: `Workspaces` (Task 2), `build_app`, `load_secret_key` (Task 3), `Accounts` (Task 1), `scrape_web_page(url, data_dir)`, `output_path(url, data_dir)`.
- Produces: dans `app.py`, `workspaces = Workspaces(config.DATA_DIR, embedding_model, create_watsonx_llm)` remplace `indexer` ; `user_id(request: gr.Request) -> int` (lève `PermissionError` si `request.username` est vide) ; `create_app() -> FastAPI` (application d'authentification avec Gradio monté sur `/app`, `auth_dependency=current_user`) ; `main()` appelle `uvicorn.run(create_app(), host="127.0.0.1", port=7860)`. `load_index`, `current_status`, `reembed`, `process_url`, `chat` reçoivent `request: gr.Request` en dernier paramètre et utilisent `workspaces.indexer(user_id(request))`.

- [ ] **Step 1: Adapter `test_app.py`** : `FakeIndexer` et `FakeWorkspaces` (`indexer(uid)` renvoie un `FakeIndexer` par utilisateur, `scraped_dir(uid)` un dossier temporaire) ; requêtes factices `SimpleNamespace(username="1")`. Anciennes assertions conservées avec le paramètre `request`. Nouvelles assertions :
```python
app.reembed("llama3.2", SimpleNamespace(username="1"))
assert fake.for_user[1].requests == 1 and fake.for_user[2].requests == 0   # A n'atteint pas B
expect(PermissionError, app.user_id, SimpleNamespace(username=None))       # sans identité : rien touché
# chat de l'utilisateur 2 lit le knowledge_base de 2 seulement
# main() appelle uvicorn.run une fois, host 127.0.0.1, port 7860, sans load ni build
```
Vérification clé de la conception : avec un `Accounts` temporaire, s'inscrire par `TestClient` puis `GET /app/` doit répondre 200 (et `GET /app/` sans cookie, 303 vers `/login`) ; le cookie de session posé par l'application parente est donc bien lu dans `auth_dependency`. Si ce n'est pas le cas, s'arrêter et corriger `build_app` avant la suite.
- [ ] **Step 2: Lancer `.venv/Scripts/python test_app.py`** — attendu : échec
- [ ] **Step 3: Modifier `app.py`** : remplacer l'`indexer` global, ajouter `request: gr.Request` aux fonctions (Gradio l'injecte d'après l'annotation), `process_url` passe `data_dir=str(workspaces.scraped_dir(uid))` à `scrape_web_page` et `output_path`, `create_app`, `main`. `gr.Timer` et `demo.load` appellent les fonctions avec la requête.
- [ ] **Step 4: Lancer `test_app.py`** — attendu : `app ok`

### Task 5: Ligne de commande, documentation, vérification finale

**Files:**
- Modify: `main.py`, `README.md`, `modules/__init__.py`, `test_accounts.py` (test de `--user`)

**Interfaces:**
- Consumes: `Accounts.user_id`, `Workspaces`, `config.DATA_DIR`.

- [ ] **Step 1: Écrire le test de `main.py`** : sans `--user` ou avec un nom inconnu, `main()` sort avec un message (`SystemExit`) et ne crée aucun dossier d'espace ; avec un nom connu, l'espace utilisé est `data/users/u<id>/`. (`Accounts` et `Workspaces` temporaires.)
- [ ] **Step 2: Lancer ce test** — attendu : échec
- [ ] **Step 3: Modifier `main.py`** : option obligatoire `--user NOM` ; `Accounts(<DATA_DIR>/users.db).user_id(nom)` ; `scrape_web_page(url, data_dir=...)` ; `Workspaces.indexer(uid)` au lieu de l'`Indexer` construit sur `config.CHROMA_DIR`.
- [ ] **Step 4: README (français)** : comptes et inscription, `RAG_SECRET_KEY`, arborescence `data/`, lancement (`python app.py`, puis `http://127.0.0.1:7860`), `--user` pour la ligne de commande, section « Limites » (liste de la conception), tests ajoutés (`test_accounts.py`, `test_workspaces.py`, `test_auth_web.py`). `modules/__init__.py` : mentionner `accounts`, `workspaces`, `auth_web`.
- [ ] **Step 5: Lancer toute la suite** : `smoke_test.py`, `test_indexing.py`, `test_accounts.py`, `test_workspaces.py`, `test_auth_web.py`, `test_app.py` — attendu : tout passe, hors les trois contrôles connus de `test_indexing.py`
- [ ] **Step 6: Vérification en vrai** : lancer `python app.py` (aucun modèle chargé au démarrage), `GET http://127.0.0.1:7860/login` répond 200, `GET /app/` sans cookie redirige vers `/login` ; arrêter le serveur. Noter que la construction réelle avec `bge-m3` et `llama3.2` n'est pas vérifiée si Ollama ne répond pas.
