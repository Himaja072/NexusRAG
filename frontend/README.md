# NexusRAG UI

React (Vite) frontend for the NexusRAG enterprise RAG backend.

**Features:** token login, role badge (Employee / HR / Finance / Admin), streaming answers over SSE, source citations, refusal notice, stop button, session expiry handling.

## Run
```bash
# 1. start the FastAPI backend on http://localhost:8000
# 2. then:
npm install
npm run dev
```
Open http://localhost:5173. Requests to `/api/*` are proxied to the backend (see `vite.config.js`).

## Connect to your API
Edit the paths and event shape at the top of `src/api.js` to match your FastAPI routes.

## Structure
- `src/api.js`: login and streaming client (fetch + ReadableStream, so the Authorization header works)
- `src/App.jsx`: Login, Chat and Message components
- `src/styles.css`: styling
