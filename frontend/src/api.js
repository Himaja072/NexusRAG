
const BASE = "/api";

export async function login(username, password) {
  const res = await fetch(`${BASE}/auth/token`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });

  if (!res.ok) {
    throw new Error(
      res.status === 401
        ? "Wrong username or password."
        : `Login failed (${res.status}).`
    );
  }

  return res.json();
}

export async function streamAnswer(
  question,
  token,
  role,
  { onToken, onDone, onRetrieval, signal }
) {
  const res = await fetch(`${BASE}/query/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ question, role, stream: true }),
    signal,
  });

  if (res.status === 401) throw new Error("SESSION_EXPIRED");

  if (!res.ok || !res.body) {
    throw new Error(`Request failed (${res.status}): ${await res.text()}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  function processEvent(block) {
    const data = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trim())
      .join("\n");

    if (!data || data === "[DONE]") return;

    try {
      const evt = JSON.parse(data);

      if (evt.event === "retrieval") onRetrieval?.(evt);
      if (evt.event === "token") onToken?.(evt.text || "");
      if (evt.event === "final") onDone?.(evt.answer);
    } catch (err) {
      console.error("SSE parsing error:", err);
    }
  }

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() || "";

    blocks.forEach(processEvent);
  }

  buffer += decoder.decode();
  if (buffer.trim()) processEvent(buffer);
}
