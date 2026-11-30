"""NexusRAG Streamlit front-end: chat, evaluation lab, access control, system."""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui import api_client as api  # noqa: E402

st.set_page_config(
    page_title="NexusRAG",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
  .block-container {padding-top: 2.2rem; max-width: 1250px;}
  h1, h2, h3 {letter-spacing: -0.02em;}
  .brand {font-weight: 700; font-size: 1.35rem; letter-spacing: -0.03em;}
  .brand span {color: #4f8bf9;}
  .sub {color: #6b7280; font-size: 0.86rem; margin-top: -0.4rem;}
  .pill {display:inline-block; padding: 0.12rem 0.55rem; border-radius: 999px;
         font-size: 0.72rem; font-weight: 600; letter-spacing: 0.02em;}
  .pill-public {background:#dcfce7; color:#166534;}
  .pill-internal {background:#e0e7ff; color:#3730a3;}
  .pill-confidential {background:#fee2e2; color:#991b1b;}
  .card {border:1px solid #e5e7eb; border-radius:14px; padding:0.9rem 1.1rem; background:#fff;}
  .metric-label {color:#6b7280; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em;}
  .metric-value {font-size:1.5rem; font-weight:700; margin-top:0.1rem;}
  .cite {border-left:3px solid #4f8bf9; padding-left:0.7rem; margin:0.35rem 0;}
  .refusal {background:#fff7ed; border:1px solid #fdba74; border-radius:12px; padding:0.8rem 1rem;}
  .ok {color:#166534; font-weight:600;}
  .bad {color:#991b1b; font-weight:600;}
  code {font-size: 0.82rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

DEMO_USERS = [
    ("alice", "employee-demo", "Employee", "Public + internal documents"),
    ("hana", "hr-demo", "HR", "HR confidential policies"),
    ("frank", "finance-demo", "Finance", "Finance and close documents"),
    ("admin", "admin-demo", "Admin", "Everything, including board minutes"),
]


def init_state() -> None:
    st.session_state.setdefault("token", None)
    st.session_state.setdefault("user", None)
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("page", "Ask")
    st.session_state.setdefault("pending_question", None)


def login_screen() -> None:
    st.markdown('<div class="brand">Nexus<span>RAG</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub">An evaluated, secure enterprise knowledge assistant</div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("### Sign in")
        st.caption("Role-based access is enforced at retrieval time, not after generation.")
        with st.form("login"):
            username = st.text_input("Username", value="alice")
            password = st.text_input("Password", value="employee-demo", type="password")
            submitted = st.form_submit_button("Sign in", width="stretch")
        if submitted:
            try:
                result = api.login(username, password)
            except Exception as exc:
                st.error(f"Login failed: {exc}")
            else:
                st.session_state.token = result["access_token"]
                st.session_state.user = {
                    "username": result["username"],
                    "role": result["role"],
                }
                st.rerun()
        st.markdown("#### Demo accounts")
        for user, password, role, note in DEMO_USERS:
            if st.button(f"{role}: {user} / {password}", key=f"demo-{user}", width="stretch"):
                result = api.login(user, password)
                st.session_state.token = result["access_token"]
                st.session_state.user = {"username": user, "role": result["role"]}
                st.rerun()
            st.caption(note)
    with right:
        st.markdown("### What makes this different")
        st.markdown(
            "- **Measured retrieval** - 88-question gold set, Recall@K / MRR / nDCG ablations\n"
            "- **Refuses to guess** - confidence gate plus per-claim faithfulness check\n"
            "- **Role-filtered retrieval** - restricted chunks never enter the prompt\n"
            "- **Streaming answers** with inline citations to page and snippet"
        )
        try:
            health = api.health()
            st.success(
                f"API online - {health['documents']} documents, {health['chunks']} chunks indexed"
            )
        except Exception as exc:
            st.error(f"API unreachable at {api.API_URL}: {exc}")
            st.code("make api", language="bash")


EXAMPLES = [
    "What was Acme's total revenue in 2024?",
    "How many days of paid time off do employees receive?",
    "How often must passwords be rotated?",
    "What is the approved budget for Project Bluebird?",
    "When must the month-end close be completed?",
    "What did the board decide about the Vector Labs acquisition?",
    "What is the capital of France?",
]


def pill(classification: str) -> str:
    return f'<span class="pill pill-{classification}">{classification}</span>'


def guardrail_panel(answer: dict) -> None:
    g = answer.get("guardrails", {})
    cols = st.columns(4)
    cols[0].metric("Confidence", f"{g.get('confidence', 0):.2f}", help="Top rerank score x question-term coverage")
    cols[1].metric("Threshold", f"{g.get('threshold', 0):.2f}")
    faith = g.get("faithfulness")
    cols[2].metric("Faithfulness", "-" if faith is None else f"{faith:.2f}")
    claims = g.get("claims") or []
    supported = sum(1 for c in claims if c.get("supported"))
    cols[3].metric("Claims supported", f"{supported}/{len(claims)}" if claims else "-")
    if g.get("refused"):
        st.markdown(
            f'<div class="refusal"><strong>Refused to answer.</strong> {g.get("reason", "")}<br>'
            "The evidence did not clear the confidence gate, so NexusRAG said so instead of guessing.</div>",
            unsafe_allow_html=True,
        )
    for note in g.get("notes") or []:
        st.info(note)
    unsupported = [c for c in claims if not c.get("supported")]
    if unsupported:
        with st.expander(f"{len(unsupported)} claim(s) without direct support"):
            for claim in unsupported:
                st.markdown(f"- {claim['claim']} (support {claim['support_score']:.2f})")


def render_answer(answer: dict, question: str) -> None:
    st.markdown(answer["answer"])
    citations = answer.get("citations") or []
    if citations:
        st.markdown("**Sources**")
        for citation in citations:
            st.markdown(
                f'<div class="cite"><strong>[{citation["marker"]}] {citation["doc_title"]}</strong> '
                f'&middot; page {citation["page"]}<br><span style="color:#4b5563">{citation["snippet"]}</span></div>',
                unsafe_allow_html=True,
            )
    with st.expander("Retrieval trace"):
        rows = [
            {
                "rank": r["rank"],
                "document": r["chunk"]["doc_title"],
                "page": r["chunk"]["page"],
                "class": r["chunk"]["classification"],
                "score": round(float(r.get("rerank_score") or r["score"]), 4),
            }
            for r in answer.get("retrieved", [])
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if answer.get("rewritten_query"):
            st.caption(f"Rewritten query: {answer['rewritten_query']}")
        cols = st.columns(4)
        cols[0].caption(f"retrieval {answer.get('retrieval_ms', 0):.0f} ms")
        cols[1].caption(f"generation {answer.get('generation_ms', 0):.0f} ms")
        cols[2].caption(f"{answer.get('prompt_tokens', 0) + answer.get('completion_tokens', 0)} tokens")
        cols[3].caption(f"${answer.get('cost_usd', 0):.6f}")
    st.caption("")
    guardrail_panel(answer)


def ask_page() -> None:
    role = st.session_state.user["role"]
    st.markdown("## Ask the knowledge base")
    st.caption(
        f"Signed in as **{st.session_state.user['username']}** with role **{role}**. "
        "Only documents this role may read are scored, reranked and prompted."
    )
    if not st.session_state.history:
        st.markdown("**Try one of these**")
        columns = st.columns(2)
        for index, example in enumerate(EXAMPLES):
            if columns[index % 2].button(example, key=f"ex-{index}", width="stretch"):
                st.session_state.pending_question = example
                st.rerun()

    for entry in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            render_answer(entry["answer"], entry["question"])

    question = st.chat_input("Ask about policies, finances, security or annual reports")
    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        status = st.empty()
        body = st.empty()
        final: dict | None = None
        text = ""
        try:
            for event in api.stream_query(
                st.session_state.token, question, role, top_k=6, use_rewrite=True
            ):
                if event["event"] == "retrieval":
                    status.caption(
                        f"Retrieved {len(event['chunks'])} chunks - confidence {event['confidence']:.2f}"
                    )
                elif event["event"] == "token":
                    text += event["text"]
                    body.markdown(text + "▌")
                elif event["event"] == "final":
                    final = event["answer"]
        except Exception as exc:
            st.error(f"Query failed: {exc}")
            return
        status.empty()
        if final is None:
            st.error("The stream ended without a final answer.")
            return
        body.empty()
        render_answer(final, question)
        st.session_state.history.append({"question": question, "answer": final})


@st.cache_data(ttl=30, show_spinner=False)
def fetch_report(token: str) -> dict | None:
    try:
        return api.get("/eval/report", token)
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def fetch_optional(token: str, path: str):
    try:
        return api.get(path, token)
    except Exception:
        return None


def metric_card(label: str, value: str, help_text: str = "") -> None:
    st.markdown(
        f'<div class="card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div style="color:#6b7280;font-size:0.75rem">{help_text}</div></div>',
        unsafe_allow_html=True,
    )


def run_controls(report: dict | None) -> None:
    role = st.session_state.user["role"]
    left, right = st.columns([2, 1])
    with left:
        if report:
            st.caption(
                f"Report generated {report['generated_at']} - {report['test_set_size']} pairs "
                f"({report['verified_pairs']} verified) across {len(report['rows'])} configurations."
            )
        else:
            st.warning("No evaluation report yet. Run the harness to populate the lab.")
    with right:
        if role != "admin":
            st.caption("Only the admin role can start evaluation runs.")
            return
        quick = st.toggle("Quick run (5 configs)", value=False)
        if st.button("Run evaluation", type="primary", width="stretch"):
            try:
                api.post("/eval/run", st.session_state.token, quick=quick)
                st.toast("Evaluation started")
            except Exception as exc:
                st.error(f"Could not start: {exc}")
        try:
            status = api.get("/eval/status", st.session_state.token)
            if status.get("running"):
                st.progress(0.5, text=status.get("progress", "running"))
            elif status.get("error"):
                st.error(status["error"])
        except Exception:
            pass


def ablation_tab(report: dict) -> None:
    rows = pd.DataFrame(report["rows"])
    rows["label"] = (
        rows["retrieval"].str.upper()
        + " / "
        + rows["chunk_size"].astype(str)
        + " / "
        + rows["embedding"].str.slice(0, 14)
        + " / "
        + rows["reranker"].map({True: "rerank", False: "no rerank"})
    )
    best = rows.sort_values(["mrr_at_10", "ndcg_at_10"], ascending=False).iloc[0]
    worst = rows.sort_values("mrr_at_10").iloc[0]
    with_rerank = rows[rows["reranker"]]["mrr_at_10"].mean()
    without_rerank = rows[~rows["reranker"]]["mrr_at_10"].mean()
    hybrid = rows[rows["retrieval"] == "hybrid"]["mrr_at_10"].mean()
    bm25 = rows[rows["retrieval"] == "bm25"]["mrr_at_10"].mean()

    st.markdown("#### Ablation table")
    st.caption(
        "Each row is a full re-index and re-evaluation over the gold set. "
        "Relevance is span-based, so chunk sizes stay comparable."
    )
    display = rows[
        ["config_id", "chunking", "chunk_size", "embedding", "retrieval", "reranker",
         "recall_at_5", "recall_at_10", "mrr_at_10", "ndcg_at_10", "faithfulness",
         "answer_relevance", "refusal_accuracy", "latency_p50_ms", "latency_p95_ms",
         "cost_per_query_usd"]
    ].copy()
    display.columns = [
        "config", "chunking", "size", "embedding", "retrieval", "reranker", "R@5", "R@10",
        "MRR@10", "nDCG@10", "faithfulness", "relevance", "refusal acc", "p50 ms", "p95 ms", "USD/query",
    ]
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        height=460,
        column_config={
            column: st.column_config.NumberColumn(format="%.3f")
            for column in ["R@5", "R@10", "MRR@10", "nDCG@10", "faithfulness", "relevance", "refusal acc"]
        }
        | {
            "p50 ms": st.column_config.NumberColumn(format="%.0f"),
            "p95 ms": st.column_config.NumberColumn(format="%.0f"),
            "USD/query": st.column_config.NumberColumn(format="%.6f"),
        },
    )

    cols = st.columns(4)
    with cols[0]:
        metric_card("Best MRR@10", f"{best['mrr_at_10']:.3f}", best["label"])
    with cols[1]:
        metric_card("Reranker lift", f"{with_rerank - without_rerank:+.3f}", "mean MRR@10, with vs without")
    with cols[2]:
        metric_card("Hybrid vs BM25", f"{hybrid - bm25:+.3f}", "mean MRR@10")
    with cols[3]:
        metric_card("Worst MRR@10", f"{worst['mrr_at_10']:.3f}", worst["label"])

    st.markdown("#### MRR@10 by configuration")
    st.caption("Recall@10 is 1.000 almost everywhere on a corpus this size, so ranking order is the signal.")
    chart = (
        alt.Chart(rows)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("label:N", sort="-y", axis=alt.Axis(labelAngle=-55, title=None)),
            y=alt.Y("mrr_at_10:Q", scale=alt.Scale(domain=[0.8, 1]), title="MRR@10"),
            color=alt.Color(
                "retrieval:N",
                scale=alt.Scale(domain=["bm25", "dense", "hybrid"], range=["#94a3b8", "#60a5fa", "#1d4ed8"]),
                legend=alt.Legend(title="retriever", orient="top"),
            ),
            tooltip=["label", "mrr_at_10", "ndcg_at_10", "recall_at_10", "latency_p50_ms"],
        )
        .properties(height=340)
    )
    st.altair_chart(chart, width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Quality vs speed")
        scatter = (
            alt.Chart(rows)
            .mark_circle(size=120, opacity=0.75)
            .encode(
                x=alt.X("latency_p50_ms:Q", title="p50 latency (ms)"),
                y=alt.Y("mrr_at_10:Q", scale=alt.Scale(domain=[0.8, 1]), title="MRR@10"),
                color=alt.Color("retrieval:N", legend=None,
                                scale=alt.Scale(domain=["bm25", "dense", "hybrid"],
                                                range=["#94a3b8", "#60a5fa", "#1d4ed8"])),
                size=alt.Size("chunk_size:O", legend=alt.Legend(title="chunk size")),
                tooltip=["label", "mrr_at_10", "latency_p50_ms", "cost_per_query_usd"],
            )
            .properties(height=300)
        )
        st.altair_chart(scatter, width="stretch")
    with right:
        st.markdown("#### Chunk size effect")
        chunk_chart = (
            alt.Chart(rows)
            .mark_line(point=True)
            .encode(
                x=alt.X("chunk_size:O", title="chunk size (characters)"),
                y=alt.Y("mean(recall_at_10):Q", scale=alt.Scale(domain=[0, 1]), title="mean Recall@10"),
                color=alt.Color("retrieval:N", legend=None,
                                scale=alt.Scale(domain=["bm25", "dense", "hybrid"],
                                                range=["#94a3b8", "#60a5fa", "#1d4ed8"])),
                tooltip=["retrieval:N", "mean(recall_at_10):Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(chunk_chart, width="stretch")


def quality_tab(report: dict) -> None:
    rows = pd.DataFrame(report["rows"])
    cols = st.columns(4)
    answer_metrics = report.get("answer_metrics", {})
    latency = report.get("latency", {})
    cost = report.get("cost", {})
    with cols[0]:
        metric_card("Faithfulness", f"{answer_metrics.get('faithfulness', 0):.3f}", "claims supported by evidence")
    with cols[1]:
        metric_card("Answer relevance", f"{answer_metrics.get('answer_relevance', 0):.3f}", "keyword + question coverage")
    with cols[2]:
        metric_card("Refusal accuracy", f"{answer_metrics.get('refusal_accuracy', 0):.3f}", "answers when possible, refuses when not")
    with cols[3]:
        metric_card("p50 / p95", f"{latency.get('p50_ms', 0):.0f} / {latency.get('p95_ms', 0):.0f} ms",
                    f"${cost.get('per_query_usd', 0):.6f} per query")

    st.markdown("#### Answer quality across configurations")
    chart_rows = rows.melt(
        id_vars=["config_id", "retrieval", "chunk_size", "reranker"],
        value_vars=["faithfulness", "answer_relevance", "refusal_accuracy"],
        var_name="metric",
        value_name="score",
    )
    chart_rows["config"] = (
        chart_rows["retrieval"] + "/" + chart_rows["chunk_size"].astype(str)
        + ("/rerank" if chart_rows["reranker"].iloc[0] else "")
    )
    st.altair_chart(
        alt.Chart(chart_rows)
        .mark_bar()
        .encode(
            x=alt.X("config:N", sort="-y", axis=alt.Axis(labelAngle=-55, title=None)),
            y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric:N", legend=alt.Legend(orient="top")),
            xOffset="metric:N",
            tooltip=["config", "metric", "score"],
        )
        .properties(height=320),
        width="stretch",
    )

    detail = fetch_optional(st.session_state.token, "/eval/detail")
    if not detail:
        st.caption("Claim-level detail is available to the admin role.")
        return
    st.markdown("#### Claim-level faithfulness (production configuration)")
    frame = pd.DataFrame(detail)
    failed = frame[frame["refused"]]
    low_conf = frame.sort_values("confidence").head(5)
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Refused answers: {len(failed)} / {len(frame)}**")
        st.caption("Each refusal is a case where the evidence did not clear the gate.")
        st.dataframe(
            failed[["question", "confidence", "top_docs"]].head(8),
            hide_index=True,
            width="stretch",
        )
    with right:
        st.markdown("**Lowest-confidence answers**")
        st.dataframe(
            low_conf[["question", "confidence", "faithfulness", "answer"]].head(6),
            hide_index=True,
            width="stretch",
        )


def security_tab(report: dict) -> None:
    security = report.get("security")
    if not security:
        st.warning("No security results in this report.")
        return
    passed = security["passed"]
    st.markdown(
        f"### {'Security suite passed' if passed else 'Security suite FAILED'}"
    )
    st.caption(
        "Every restricted document carries a unique canary token. The suite probes retrieval, "
        "citations and answer text for each unauthorised role, then confirms an authorised role "
        "can still read the same document (positive control)."
    )
    cases = pd.DataFrame(security["cases"])
    leaked = cases[cases["leaked"]]
    cols = st.columns(4)
    with cols[0]:
        metric_card("Cases", str(len(cases)), "role x document x probe")
    with cols[1]:
        metric_card("Leaks", str(len(leaked)), "must be zero")
    with cols[2]:
        metric_card("Canaries", str(len(security["canaries"])), "unique per document")
    with cols[3]:
        metric_card("Result", "PASS" if passed else "FAIL", "retrieval + answer + citation")
    if passed:
        st.success("No restricted document reached an unauthorised role through any channel.")
    else:
        st.error(f"{len(leaked)} leak(s) detected")
    st.dataframe(
        cases[["case_id", "role", "document", "question", "leaked", "leak_channels"]],
        hide_index=True,
        width="stretch",
        height=420,
    )
    st.markdown("#### How enforcement works")
    st.markdown(
        "1. Visibility is computed once at ingestion and stored on every chunk.\n"
        "2. BM25 postings and the vector store both take a role mask, so filtered chunks are "
        "never scored, never reranked and never prompted.\n"
        "3. A second filter runs after fusion as defence in depth.\n"
        "4. The suite asserts a positive control, so 'no leak' cannot be an artefact of a broken index."
    )


def testset_tab(report: dict) -> None:
    summary = report.get("dataset_summary", {})
    cols = st.columns(5)
    labels = [
        ("Pairs", "pairs"), ("Verified", "verified"), ("Paraphrases", "paraphrases"),
        ("Negatives", "negatives"), ("Documents", "documents"),
    ]
    for column, (label, key) in zip(cols, labels, strict=False):
        with column:
            metric_card(label, str(summary.get(key, 0)))
    st.caption(f"Role mix: {summary.get('roles', '')} - avg question length {summary.get('avg_question_chars', 0)} chars")
    rows = fetch_optional(st.session_state.token, "/eval/testset")
    if not rows:
        st.info("The gold set (including restricted spans) is visible to the admin role only.")
        return
    frame = pd.DataFrame(rows)
    origin = st.multiselect("Origin", sorted(frame["origin"].unique()), default=sorted(frame["origin"].unique()))
    filtered = frame[frame["origin"].isin(origin)]
    st.dataframe(
        filtered[["id", "question", "role", "doc_title", "page", "gold_span", "verified", "expect_refusal"]],
        hide_index=True,
        width="stretch",
        height=480,
    )


def evaluation_page() -> None:
    st.markdown("## Evaluation lab")
    st.caption(
        "Every number here comes from re-indexing the corpus and re-running the gold set. "
        "Nothing is hard-coded."
    )
    report = fetch_report(st.session_state.token)
    run_controls(report)
    if not report:
        st.info(
            "Run `python scripts/run_eval.py` (or press Run evaluation as admin) to populate "
            "the ablation table, quality metrics and the security report."
        )
        return
    tabs = st.tabs(["Ablation", "Answer quality", "Security", "Gold set"])
    with tabs[0]:
        ablation_tab(report)
    with tabs[1]:
        quality_tab(report)
    with tabs[2]:
        security_tab(report)
    with tabs[3]:
        testset_tab(report)


def documents_page() -> None:
    role = st.session_state.user["role"]
    st.markdown("## Documents")
    st.caption(f"Showing the {role} view. Restricted documents are absent, not merely hidden in the UI.")
    documents = fetch_optional(st.session_state.token, "/documents") or []
    if not documents:
        st.info("No documents visible to this role.")
        return
    frame = pd.DataFrame(documents)
    counts = frame["classification"].value_counts().to_dict()
    columns = st.columns(4)
    columns[0].metric("Documents", len(frame))
    columns[1].metric("Public", counts.get("public", 0))
    columns[2].metric("Internal", counts.get("internal", 0))
    columns[3].metric("Confidential", counts.get("confidential", 0))
    st.dataframe(
        frame[["doc_id", "title", "department", "classification", "pages", "doc_date", "source_type", "ocr_used"]],
        hide_index=True,
        width="stretch",
        height=360,
    )
    st.markdown("#### Inspect chunks")
    chosen = st.selectbox("Document", frame["doc_id"].tolist(), format_func=lambda d: frame.set_index("doc_id").loc[d, "title"])
    chunks = fetch_optional(st.session_state.token, f"/documents/{chosen}/chunks") or []
    if not chunks:
        st.warning("No chunks available for this document and role.")
        return
    st.caption(f"{len(chunks)} chunks, role-filtered at retrieval time")
    for chunk in chunks:
        with st.expander(f"p.{chunk['page']} · {chunk['chunk_id']} · {len(chunk['text'])} chars"):
            st.markdown(
                f"{pill(chunk['classification'])} <code>{chunk['chunk_id']}</code>",
                unsafe_allow_html=True,
            )
            st.write(chunk["text"])


def system_page() -> None:
    st.markdown("## System")
    info = fetch_optional(st.session_state.token, "/system") or {}
    columns = st.columns(4)
    columns[0].metric("Documents", info.get("documents", "-"))
    columns[1].metric("Chunks", info.get("chunks", "-"))
    columns[2].metric("Embeddings", info.get("embedding_provider", "-"))
    columns[3].metric("Reranker", info.get("reranker", "-"))
    st.json(info, expanded=False)

    st.markdown("#### Access control matrix")
    matrix = fetch_optional(st.session_state.token, "/access/matrix") or []
    if matrix:
        frame = pd.DataFrame(matrix)
        frame["roles"] = frame["roles"].apply(lambda roles: ", ".join(roles))
        st.dataframe(frame, hide_index=True, width="stretch", height=420)
    st.markdown("#### Enforcement points")
    st.markdown(
        "- `retrieval/bm25.py` takes a boolean role mask into the inverted index.\n"
        "- `retrieval/vector_store.py` filters by allowed roles before scoring.\n"
        "- `retrieval/retriever.py` re-filters after fusion, before reranking.\n"
        "- `evaluation/security.py` proves it with canary tokens and positive controls."
    )


def sidebar() -> str:
    user = st.session_state.user
    with st.sidebar:
        st.markdown('<div class="brand">Nexus<span>RAG</span></div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sub">{user["username"]} &middot; role <strong>{user["role"]}</strong></div>',
            unsafe_allow_html=True,
        )
        st.divider()
        page = st.radio(
            "Navigate",
            ["Ask", "Evaluation lab", "Documents", "System"],
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("Sign out", width="stretch"):
            st.session_state.token = None
            st.session_state.user = None
            st.session_state.history = []
            st.session_state.page = "Ask"
            st.rerun()
        st.caption("v1.0 · answers are cited and access-filtered")
    return page


def main() -> None:
    init_state()
    if not st.session_state.token:
        login_screen()
        return
    page = sidebar()
    if page == "Ask":
        ask_page()
    elif page == "Evaluation lab":
        evaluation_page()
    elif page == "Documents":
        documents_page()
    else:
        system_page()


main()
