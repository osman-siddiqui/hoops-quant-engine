Markdown
# Technical Handoff: `hoops-quant-engine`

**Date:** December 6, 2026  
**Project:** `hoops-quant-engine` (Head-to-Head 9-Category Fantasy Basketball Analytics & Multi-Week Series Simulation Engine)  
**Target League:** Yahoo Fantasy Basketball NBA League `466.l.44624` (`https://basketball.fantasysports.yahoo.com/nba/44624/`)  
**Workspace Path:** `/Users/osmansiddiqui/Developer/hoops-quant-engine`  

---

## 1. Executive Summary & Current Status

`hoops-quant-engine` is designed to ingest H2H 9-category fantasy basketball league data, run multi-week series and weekly matchup simulations, and expose results via an API and CLI/database workflow.

### What Is Working
* **Local Infrastructure & Port Isolation:** Docker services are running with `hoops-quant-api` bound to host port `8001` (`8001->8000/tcp`) and `paperless-webserver` occupying host port `8000` (`8000->8000/tcp`).
* **Yahoo OAuth 2.0 Flow & Token Persistence:** Authorization code generation (`https://api.login.yahoo.com/oauth2/request_auth`) and token exchange (`https://api.login.yahoo.com/oauth2/get_token`) succeed using the registered redirect URI `https://localhost:8675` (port `8675` avoids the port `8000` collision). Tokens (`access_token`, `refresh_token`, `expires_in: 3600`, `obtained_at`) are persisted in `.yahoo_tokens.json` with `0600` permissions.

### Active Blocker (Defect)
* **Yahoo Fantasy API `403 Forbidden`:** Authenticated requests with a valid Bearer token to `https://fantasysports.yahooapis.com/fantasy/v2/league/466.l.44624?format=json` and `https://fantasysports.yahooapis.com/fantasy/v2/users;use_login=1/games;game_keys=nba/leagues?format=json` (and `game_keys=466`) consistently fail with:
  ```json
  {
    "error": {
      "xml:lang": "en-us",
      "yahoo:uri": "/fantasy/v2/league/466.l.44624?format=json",
      "description": "This application is not authorized to perform this action.",
      "detail": ""
    }
  }
Diagnosis: This is an app-level Fantasy Sports API entitlement/authorization gate on Yahoo's backend (App ID TGTi8te1, Client ID prefix <redacted>), not a port conflict, redirect URI mismatch, or token exchange error.
2. Technology Stack & Environment
Runtime & Language: Python 3.12 (via Miniconda / .venv)
Containerization & Services: Docker / Docker Compose on Apple M2 Mac mini
hoops-quant-api: exposed on 127.0.0.1:8001 / 0.0.0.0:8001 -> container port 8000
paperless-webserver: exposed on 0.0.0.0:8000 -> container port 8000
External API & Auth: Yahoo OAuth 2.0 (api.login.yahoo.com) and Yahoo Fantasy Sports API v2 (fantasysports.yahooapis.com)
Local Development & AI Tooling: VS Code, local LLM tooling (Ollama / Continue), shell scripts, and local JSON/environment configuration
3. Repository File Structure
Because exact directory contents were not listed directly in the session transcript, the layout below documents the confirmed paths and the expected/standard structure for hoops-quant-engine so the next engineer or session can orient immediately. Confirm exact tree paths with find . -maxdepth 4 -not -path '*/.*' before editing.
Plaintext
/Users/osmansiddiqui/Developer/hoops-quant-engine/
├── .env                          # Local runtime config (YAHOO_CLIENT_ID, YAHOO_CLIENT_SECRET, YAHOO_REDIRECT_URI, YAHOO_LEAGUE_KEY, API_PORT) [gitignored]
├── .yahoo_tokens.json            # Persisted Yahoo OAuth access/refresh tokens & metadata (chmod 0600) [gitignored]
├── docker-compose.yml            # Service definitions (hoops-quant-api on 8001; external/shared ports like 8000)
├── pyproject.toml / requirements.txt
├── app/                          # (Expected) FastAPI / backend service & ingestion/simulation modules
│   ├── main.py                   # API entrypoint served via Docker on port 8001
│   ├── yahoo/                    # OAuth client, token manager, Fantasy API client, parsers
│   └── simulation/               # 9-cat matchup & multi-week series simulation engines
├── data/ / fixtures/             # (Recommended) Local league/player/matchup fixtures for offline dev while 403 persists
└── tests/                        # Unit and integration tests
4. Key Files & Configuration Details
File / Artifact	Purpose & Status	Key Details & Notes
.env	Environment configuration (local only; never commit)	Holds YAHOO_CLIENT_ID, YAHOO_CLIENT_SECRET, YAHOO_REDIRECT_URI=https://localhost:8675, YAHOO_LEAGUE_KEY=466.l.44624, and API_PORT=8001. Must match Yahoo Developer Console character-for-character.
.yahoo_tokens.json	OAuth token store (chmod 0600, local only; never commit)	Contains access_token, refresh_token, expires_in (3600 seconds / 1 hour), token_type, and obtained_at (epoch seconds).
Yahoo Developer App (Hoops Quant Engine)	External OAuth app registration	App ID: TGTi8te1; Client Type: Confidential Client; Redirect URI: https://localhost:8675; API Permission: Fantasy Sports - Read enabled.
/tmp/yahoo_local_cert.pem & /tmp/yahoo_local_key.pem	Temporary self-signed TLS cert/key for local HTTPS callback	Generated via openssl req -x509 ... -subj "/CN=localhost" for capturing OAuth codes on https://127.0.0.1:8675 when needed.
hoops-quant-api container	Running API container	Mapped to host port 8001 (8001->8000/tcp). Avoid binding new local/dev servers to host port 8000 (used by paperless-webserver).
5. Troubleshooting History (What Was Tried & Why)
Port 8000 Callback Failures: Initial OAuth redirect attempts targeting localhost:8000 failed in Safari. Checking lsof -i :8000 and docker ps confirmed paperless-webserver owns host port 8000.
Redirect URI Protocol & Port Alignment: Yahoo's developer portal rejected http:// redirect URIs (URI must be https.). The redirect URI was updated to https://localhost:8675 in the Yahoo app and aligned in .env (after fixing a for-loop IndentationError in an inline .env update snippet).
Token Exchange vs. Fantasy API 403: Authorization codes were successfully exchanged for tokens with expires_in: 3600, proving OAuth client credentials and redirect handling work. Subsequent calls to Fantasy API endpoints with Authorization: Bearer <access_token>, User-Agent, and Accept: application/json still returned 403 Forbidden ("This application is not authorized to perform this action."), isolating the issue to Yahoo backend API entitlement.
6. Recommended Next Steps
Decouple Development from Live Yahoo Polling:
Implement automatic refresh_token rotation when time.time() >= obtained_at + expires_in - buffer (persisting updated tokens atomically with 0600 permissions).
Build a local fixture/snapshot loader for league 466.l.44624 (rosters, scoring categories, weekly matchups, and player 9-cat distributions) so simulation and API endpoints can be developed and tested end-to-end immediately.
Track Yahoo Fantasy API Entitlement:
Verify API access/entitlement status on Yahoo's Fantasy Sports developer portal for App ID TGTi8te1 / Client ID <redacted>....
Once 200 OK is returned by /fantasy/v2/league/466.l.44624?format=json, switch the ingestion adapter from fixture mode to live Yahoo polling and validate response schemas against fixture contracts.