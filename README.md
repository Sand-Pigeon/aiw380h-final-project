# Counsel RAG Bot — Code Snapshot

This is a snapshot of the essential source files (`src/` backend, `frontend/` Streamlit UI).
It won't run standalone from here — it depends on the data, vectorstore, `.venv`, and `.env`
that live in the actual working repo at `~/Documents/School/AI380H/Final Project`. Use the
commands below from that repo to actually run the app.

## Run locally

```bash
cd "/home/azir/Documents/School/AI380H/Final Project/.claude/worktrees/frontend-implementation"
uv run streamlit run frontend/app.py
```

Opens at http://localhost:8501.

Prerequisites: Ollama running locally with `qwen3:8b` / `qwen3:14b` pulled, and a `.env`
(in the main repo root) with `OPENAI_KEY` / `CLAUDE_KEY` set for the GPT-4o-mini / Claude
Haiku backends.

## Share with others (Cloudflare quick tunnel)

```bash
cd "/home/azir/Documents/School/AI380H/Final Project/.claude/worktrees/frontend-implementation/frontend"
../.venv/bin/streamlit run app.py --server.headless true --server.port 8501 --server.address 127.0.0.1 > /tmp/counsel_streamlit.log 2>&1 &
disown

~/.local/bin/cloudflared tunnel --url http://localhost:8501 > /tmp/counsel_tunnel.log 2>&1 &
disown

grep trycloudflare.com /tmp/counsel_tunnel.log
```

Stop it:

```bash
pkill -f "streamlit run app.py"
pkill -f "cloudflared tunnel"
```

Note: this gives anyone with the link full access, billed to your own API keys for the
GPT/Claude backends — don't post the link publicly.
# aiw380h-final-project
