import { useEffect, useRef, useState } from "react";
import { login, streamAnswer } from "./api.js";

const SESSION_KEY = "nexusrag_session";

function Login({ onSuccess }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const data = await login(username, password);
      onSuccess({
  token: data.access_token,
  role: data.role,
  username: data.username || username,
});
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="login">
      <h1>NexusRAG</h1>
      <p className="lede">Ask questions about company documents. Answers show their sources.</p>
      <form onSubmit={submit}>
        <label>Username<input value={username} onChange={(e) => setUsername(e.target.value)} autoFocus required /></label>
        <label>Password<input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        {error && <p className="error" role="alert">{error}</p>}
        <button disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
      </form>
    </main>
  );
}

function Message({ m }) {
  return (
    <article className={`msg ${m.role}`}>
      <p className="text">{m.text || (m.streaming ? "Searching documents…" : "")}</p>
      {m.refused && <p className="note">Not enough support in the documents, so no answer was given.</p>}
      {m.citations?.length > 0 && (
        <ul className="sources" aria-label="Sources">
          {m.citations.map((c, i) => (
            <li key={i}>
              <strong>{c.source}{c.page ? `, p. ${c.page}` : ""}</strong>
              {c.snippet && <span>{c.snippet}</span>}
            </li>
          ))}
        </ul>
      )}
    </article>
  );
}

function Chat({ session, onLogout }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const endRef = useRef(null);
  const abortRef = useRef(null);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  const patchLast = (fn) => setMessages((prev) => prev.map((m, i) => (i === prev.length - 1 ? fn(m) : m)));

  async function ask(e) {
    e.preventDefault();
    const question = input.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);
    setMessages((prev) => [...prev, { role: "user", text: question }, { role: "assistant", text: "", streaming: true }]);
    abortRef.current = new AbortController();
    try {
    await streamAnswer(question, session.token, session.role, {      
      signal: abortRef.current.signal,
        onToken: (t) => patchLast((m) => ({ ...m, text: m.text + t })),
        onDone: (answer) =>
  patchLast((m) => ({
    ...m,
    text: answer.answer,
    streaming: false,
    citations: (answer.citations || []).map((c) => ({
      source: c.source || c.doc_title || c.doc_id || "Document",
      page: c.page,
      snippet: c.snippet,
    })),
    refused: answer.guardrails?.refused || false,
  })),
    } catch (err) {
      if (err.message === "SESSION_EXPIRED") return onLogout();
      if (err.name !== "AbortError") patchLast((m) => ({ ...m, streaming: false, text: m.text || "Something went wrong. Check that the API is running, then try again." }));
    } finally {
      patchLast((m) => ({ ...m, streaming: false }));
      setBusy(false);
    }
  }

  return (
    <div className="chat">
      <header>
        <h1>NexusRAG</h1>
        <div className="who">
          <span className="role">{session.role}</span>
          <span>{session.username}</span>
          <button className="ghost" onClick={onLogout}>Sign out</button>
        </div>
      </header>
      <section className="thread" aria-live="polite">
        {messages.length === 0 && <p className="empty">Try: “How many days of paid leave do new hires get?” You only see answers from documents your role can access.</p>}
        {messages.map((m, i) => <Message key={i} m={m} />)}
        <div ref={endRef} />
      </section>
      <form className="composer" onSubmit={ask}>
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask a question" aria-label="Question" />
        {busy ? <button type="button" onClick={() => abortRef.current?.abort()}>Stop</button> : <button disabled={!input.trim()}>Ask</button>}
      </form>
    </div>
  );
}

export default function App() {
  // sessionStorage keeps the login across refreshes but clears when the tab closes.
  const [session, setSession] = useState(() => {
    try { return JSON.parse(sessionStorage.getItem(SESSION_KEY)); } catch { return null; }
  });
  const save = (s) => { sessionStorage.setItem(SESSION_KEY, JSON.stringify(s)); setSession(s); };
  const logout = () => { sessionStorage.removeItem(SESSION_KEY); setSession(null); };
  return session ? <Chat session={session} onLogout={logout} /> : <Login onSuccess={save} />;
}
