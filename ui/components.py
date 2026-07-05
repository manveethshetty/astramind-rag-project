"""
ui/components.py
Reusable rendering pieces for app.py: custom CSS injection, sidebar stats,
evidence/citation cards, and a live retrieval status timeline.
Kept separate from app.py so the main app file stays focused on flow/logic,
not markup.
"""

import streamlit as st
from typing import List, Dict, Any


def inject_custom_css():
    """
    Injects the design system: fonts, color tokens, and component styling.
    Called once at the top of app.py.
    """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

        :root {
            --bg-base: #0B0E14;
            --bg-panel: #141922;
            --accent-cyan: #4FD1C5;
            --accent-amber: #E8A23D;
            --text-primary: #E6EDF3;
            --text-muted: #7C8798;
        }

        .stApp {
            background-color: var(--bg-base);
            font-family: 'Inter', sans-serif;
        }

        h1, h2, h3 {
            font-family: 'Space Grotesk', sans-serif !important;
            color: var(--text-primary) !important;
        }

        section[data-testid="stSidebar"] {
            background-color: var(--bg-panel);
            border-right: 1px solid rgba(255,255,255,0.06);
        }

        .chunk-card {
            background: var(--bg-panel);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 8px;
            padding: 10px 12px;
            margin-bottom: 8px;
        }
        .chunk-card-header {
            display: flex;
            justify-content: space-between;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: var(--text-muted);
            margin-bottom: 6px;
        }
        .chunk-source {
            color: var(--text-primary);
            font-weight: 600;
        }
        .confidence-value {
            font-family: 'JetBrains Mono', monospace;
            color: var(--accent-cyan);
            font-weight: 600;
        }
        .score-bar-track {
            width: 100%;
            height: 6px;
            background: rgba(255,255,255,0.08);
            border-radius: 3px;
            overflow: hidden;
            margin-bottom: 10px;
        }
        .score-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--accent-cyan), var(--accent-amber));
            border-radius: 3px;
        }
        .chunk-preview {
            font-size: 13px;
            color: var(--text-muted);
            line-height: 1.5;
        }

        .stat-row {
            display: flex;
            justify-content: space-between;
            font-size: 13px;
            padding: 6px 0;
            border-bottom: 1px solid rgba(255,255,255,0.06);
        }
        .stat-label { color: var(--text-muted); }
        .stat-value {
            font-family: 'JetBrains Mono', monospace;
            color: var(--text-primary);
            font-weight: 600;
        }

        @media (max-width: 900px) {
            div[data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
            }
        }

        /* Console header */
        .console-header {
            border-top: 2px solid var(--accent-cyan);
            border-bottom: 2px solid var(--accent-cyan);
            padding: 18px 4px;
            margin-bottom: 20px;
        }
        .console-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 30px;
            font-weight: 700;
            letter-spacing: 1px;
            color: var(--text-primary);
            margin: 0;
        }
        .console-title .mono-tag {
            font-family: 'JetBrains Mono', monospace;
            color: var(--accent-cyan);
        }
        .console-subtitle {
            font-family: 'JetBrains Mono', monospace;
            font-size: 13px;
            color: var(--text-muted);
            letter-spacing: 0.5px;
            margin-top: 4px;
        }
        .badge-row {
            display: flex;
            gap: 8px;
            margin-top: 14px;
            flex-wrap: wrap;
        }
        .stack-badge {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.5px;
            padding: 4px 10px;
            border-radius: 4px;
            border: 1px solid rgba(79, 209, 197, 0.4);
            color: var(--accent-cyan);
            background: rgba(79, 209, 197, 0.08);
        }
        .stack-badge.amber {
            border-color: rgba(232, 162, 61, 0.4);
            color: var(--accent-amber);
            background: rgba(232, 162, 61, 0.08);
        }

        /* Empty states */
        .empty-state {
            text-align: center;
            padding: 40px 20px;
            color: var(--text-muted);
        }
        .empty-state-icon {
            font-size: 28px;
            margin-bottom: 12px;
            opacity: 0.6;
        }
        .empty-state-title {
            font-family: 'Space Grotesk', sans-serif;
            color: var(--text-primary);
            font-size: 15px;
            margin-bottom: 6px;
        }
        .empty-state-step {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: var(--text-muted);
            margin: 4px 0;
        }
        .empty-divider {
            border: none;
            border-top: 1px solid rgba(255,255,255,0.08);
            margin: 16px 0;
        }

        /* Supported formats checklist in sidebar */
        .format-check {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: var(--accent-cyan);
            margin: 3px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(num_chunks: int = 0):
    """Renders the top console-style header with title, tech stack badges,
    and a live knowledge-base readiness indicator."""
    if num_chunks > 0:
        status_text = f"Knowledge Base Ready &nbsp;•&nbsp; {num_chunks} Chunks Indexed"
        status_color = "var(--accent-cyan)"
    else:
        status_text = "Knowledge Base Empty &nbsp;•&nbsp; Upload a document to begin"
        status_color = "var(--text-muted)"

    st.markdown(
        f"""
        <div class="console-header">
            <div class="console-title"><span class="mono-tag">ASTRAMIND //</span> AI RESEARCH CONSOLE</div>
            <div class="console-subtitle">HYBRID RETRIEVAL ENGINE — SEMANTIC + KEYWORD SEARCH, GROUNDED GENERATION</div>
            <div class="badge-row">
                <span class="stack-badge">BGE</span>
                <span class="stack-badge amber">CHROMA</span>
                <span class="stack-badge">BM25</span>
                <span class="stack-badge amber">GROQ</span>
            </div>
            <div style="margin-top: 10px; font-family: 'JetBrains Mono', monospace; font-size: 12px; color: {status_color};">
                {status_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chat_empty_state():
    """Placeholder shown in the conversation column before the first question."""
    st.markdown(
        """
        <hr class="empty-divider">
        <div class="empty-state">
            <div class="empty-state-icon">◆</div>
            <div class="empty-state-title">Ready to answer questions using your uploaded documents.</div>
            <div class="empty-state-step">Upload a document in the sidebar, then ask anything below.</div>
        </div>
        <hr class="empty-divider">
        """,
        unsafe_allow_html=True,
    )


def render_supported_formats():
    """Small checklist of supported upload formats, shown near the uploader."""
    st.markdown(
        """
        <div class="format-check">✓ PDF</div>
        <div class="format-check">✓ DOCX</div>
        <div class="format-check">✓ TXT</div>
        <div class="format-check">✓ Markdown</div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_stats(num_files: int, num_chunks: int):
    """Renders the 'Knowledge Base' stat block in the sidebar."""
    st.markdown("#### Knowledge Base")
    stats = [
        ("Documents", str(num_files)),
        ("Chunks", str(num_chunks)),
        ("Embedding", "BGE Small"),
        ("Vector DB", "Chroma"),
        ("Retriever", "Hybrid"),
    ]
    rows = "".join(
        f'<div class="stat-row"><span class="stat-label">{label}</span>'
        f'<span class="stat-value">{value}</span></div>'
        for label, value in stats
    )
    st.markdown(rows, unsafe_allow_html=True)


def render_chunk_card(chunk: Dict[str, Any], index: int):
    """
    Renders one evidence/citation card: source, page, confidence bar,
    and a collapsible preview of the chunk's text.
    """
    confidence_pct = max(0, min(100, round(chunk["score"] * 100)))
    preview = chunk["text"][:400]

    st.markdown(
        f"""
        <div class="chunk-card">
            <div class="chunk-card-header">
                <span class="chunk-source">{chunk['source']}</span>
                <span>Page {chunk['page']}</span>
                <span class="confidence-value">Similarity {confidence_pct}%</span>
            </div>
            <div class="score-bar-track">
                <div class="score-bar-fill" style="width: {confidence_pct}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander(f"View passage — Chunk {index}"):
        st.markdown(f'<div class="chunk-preview">{preview}...</div>', unsafe_allow_html=True)


def render_evidence_panel(context_chunks: List[Dict[str, Any]]):
    """Renders the full evidence column: a card per retrieved chunk."""
    st.markdown("#### Evidence")
    st.markdown('<hr class="empty-divider" style="margin-top: -8px;">', unsafe_allow_html=True)
    if not context_chunks:
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-state-icon">▤</div>
                <div class="empty-state-title">Waiting for retrieval</div>
                <div class="empty-state-step">1. Upload documents</div>
                <div class="empty-state-step">↓</div>
                <div class="empty-state-step">2. Ask a question</div>
                <div class="empty-state-step">↓</div>
                <div class="empty-state-step">3. Retrieved chunks appear here</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    for i, chunk in enumerate(context_chunks, start=1):
        render_chunk_card(chunk, i)