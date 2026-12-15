# Comptes utilisateurs et espaces isolés — conception

Date : 2026-12-15. Statut : en attente d'approbation.

## Intention

Chaque personne se connecte avec un compte (nom d'utilisateur et mot de passe), scrape ses propres URL, et le chat ne retrouve que ses propres pages. L'identité vient d'une session vérifiée par le serveur, jamais d'un champ saisi dans la page ni du LLM : c'est le principe *Authorization-First Retrieval*. Le périmètre de recherche est fixé avant toute recherche, par la structure des dossiers.

Dit par l'utilisateur : une vraie page de connexion avec mots de passe ; OAuth est annulé ; Django n'est pas nécessaire si Gradio suffit ; option B choisie (application FastAPI autour de Gradio, pages `/login` et `/register` écrites pour le projet).

## Objectifs

- Pages `/login`, `/register` et déconnexion, avec mots de passe hachés (`bcrypt`).
- Session par cookie signé, qui survit au redémarrage.
- Un espace par utilisateur : ses pages scrapées, ses versions d'index, son `Indexer`, sa progression.
- Impossible de lire ou de modifier l'espace d'un autre, y compris par un nom d'utilisateur piégé.
- Réutiliser sans réécrire : `Indexer`, `versions.py`, `retrievers.py`, `load_documents(data_dir)`.

## Hors périmètre

OAuth, réinitialisation du mot de passe, e-mail, administration, suppression de compte, partage de pages entre utilisateurs, HTTPS, migration automatique des anciens dossiers `chroma_db/` et `scraped_data/` (ils ne sont ni lus ni supprimés), filtrage par métadonnées.

## Ce qui rendrait la conception ratée même si elle « marche »

Un seul retriever qui répond avec une page d'un autre utilisateur ; un nom d'utilisateur qui sort de son dossier ; une session valable après déconnexion ; un message d'erreur qui révèle si un compte existe.

## Contraintes

Python 3.14.7, Gradio 6.32.0, FastAPI 0.165, Starlette 1.10, `bcrypt` 5.0 et `httpx` déjà installés. À ajouter : `itsdangerous` (cookie signé de Starlette) et `python-multipart` (formulaires). Application locale, `127.0.0.1`. Les règles existantes restent : le démarrage ne vectorise rien et ne construit rien ; une version n'est activée qu'après la réussite des six retrievers.

## Approches étudiées

- **A. `auth=` de Gradio** : le plus court, mais pas d'inscription ni de page à soi, sessions perdues au redémarrage.
- **B. FastAPI autour de Gradio (choisie)** : pages, inscription, déconnexion et sessions maîtrisées. Coûte deux dépendances et un nouveau lancement par `uvicorn`.
- **C. Django** : réécriture de l'interface et de l'`Indexer` pour obtenir ce que FastAPI donne déjà. Écartée.

## Conception

### Comptes (`modules/accounts.py`, nouveau)

- Stockage SQLite (`sqlite3`, bibliothèque standard) dans `data/users.db` : `users(id INTEGER PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE, password_hash BLOB, created REAL)`.
- Nom : 3 à 32 caractères parmi `A-Z a-z 0-9 _ . -`, unique sans tenir compte de la casse. Mot de passe : 8 caractères au moins, 72 octets UTF-8 au plus (limite de `bcrypt`, refusée au lieu d'être tronquée).
- Fonctions : `create_user(name, password)`, `verify(name, password)` → `id` ou `None`. Pour un nom inconnu, `verify` compare quand même avec un faux hash, pour que le temps de réponse ne révèle pas si le compte existe.
- Limite d'essais ratés : 5 échecs par nom en 5 minutes, puis refus pendant 5 minutes. En mémoire (limite connue : remise à zéro au redémarrage).
- Sessions côté serveur, dans la même base : `sessions(token TEXT PRIMARY KEY, user_id INTEGER, expires REAL)`. `open_session(user_id)` crée un jeton aléatoire valable 7 jours ; `session_user(token)` renvoie l'identifiant ou `None` (inconnu ou expiré) ; `close_session(token)` supprime la ligne. Ainsi un cookie copié avant la déconnexion ne marche plus après. *(Ajout à la conception d'origine, qui mettait l'identifiant dans le cookie.)*

### Espaces (`modules/workspaces.py`, nouveau)

- Le dossier vient de l'**identifiant numérique** : `data/users/u<id>/scraped_data/` et `data/users/u<id>/chroma_db/`. Le nom saisi n'entre jamais dans un chemin.
- `workspace(user_id)` crée à la demande, sous verrou, un `Indexer` par utilisateur et le garde dans un dictionnaire.
- Les constructions de tous les utilisateurs se font l'une après l'autre (un verrou partagé donné aux `Indexer`) : un seul modèle d'embedding sur CPU. Les demandes restent mises en file par utilisateur, comme aujourd'hui.
- Le modèle d'embedding reste partagé (`lru_cache`).

### Application web (`app.py`, modifié)

- `FastAPI` + `SessionMiddleware` (clé secrète lue dans `RAG_SECRET_KEY`, sinon générée une fois et enregistrée dans `data/secret_key`) : cookie `HttpOnly`, `SameSite=Lax`, durée de 7 jours. Le cookie ne contient qu'un jeton aléatoire, jamais l'identifiant ; le serveur retrouve l'utilisateur dans la table `sessions`.
- Routes : `GET/POST /login`, `GET/POST /register`, `POST /logout`, `/` renvoie vers `/app` ou `/login`. Les formulaires portent un jeton CSRF stocké dans la session. Erreur de connexion : toujours « Nom ou mot de passe incorrect ».
- Gradio monté sur `/app` avec `auth_dependency` : renvoie l'identifiant de la session, ou `None`. Une requête sans session vers `/app` est redirigée vers `/login`.
- Les fonctions de l'interface (`process_url`, `reembed`, `chat`, chargement, minuterie de statut) reçoivent `gr.Request`, prennent l'identifiant dans `request.username` et travaillent dans `workspace(id)`. Elles n'acceptent aucun identifiant venant du navigateur.
- `main()` lance `uvicorn` sur `127.0.0.1:7860`. L'index de l'utilisateur est chargé à sa première visite (sans construction), pas au démarrage du serveur.
- Les données scrapées passent par un dossier donné à `output_path` et `scrape_web_page` (paramètre `data_dir`), comme `load_documents` l'accepte déjà.

### Ligne de commande (`main.py`)

`--user NOM` choisit l'espace d'un compte existant, sans mot de passe : qui peut lancer le script a déjà accès aux fichiers. Sans `--user`, le script refuse de démarrer. *(Mon choix.)*

### Tests

- `test_accounts.py` : création et vérification, noms et mots de passe refusés, nom inconnu et mauvais mot de passe indiscernables, limite d'essais, inscription en double (casse comprise).
- Avec `TestClient` : accès à `/app` sans session redirigé ; connexion puis accès ; après la déconnexion, l'ancien cookie rejoué est refusé ; formulaire sans jeton CSRF refusé ; cookie modifié refusé.
- Isolation (modèles factices comme `smoke_test.py`) : deux utilisateurs, pages différentes, pour chacun des six retrievers aucun résultat ne contient une URL de l'autre ; reconstruire l'espace de A ne change rien à celui de B ; noms comme `../x` refusés à l'inscription.
- Les tests existants restent verts.

### Documentation

README : comptes, variable `RAG_SECRET_KEY`, structure `data/`, limites ci-dessous.

## Limites à écrire dans le README

- Cookie sans `Secure` (HTTP local) : à placer derrière HTTPS avant tout accès réseau.
- Limite d'essais en mémoire, inscription ouverte à qui atteint le serveur.
- Pas de réinitialisation du mot de passe : un oubli demande une intervention sur la base.
- Chaque utilisateur vectorise ses pages séparément, même si une URL est déjà chez un autre.
- Tous les index chargés restent en mémoire.
- Les anciens dossiers `chroma_db/` et `scraped_data/` ne sont pas migrés.

## Laissé à l'implémenteur

Mise en page des formulaires (HTML simple, sans bibliothèque), messages exacts, noms de variables, choix du nombre de tours de `bcrypt` (défaut de la bibliothèque), structure des tests. La façon dont `SessionMiddleware` du parent atteint l'application Gradio montée est à vérifier par un test avant de bâtir dessus.
