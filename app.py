"""IntelliChat – conversational AI assistant with document chat (Streamlit UI).

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
import logging
import time
from datetime import datetime

import streamlit as st

from config.settings import get_settings
from database.db_manager import DatabaseManager
from modules.answer_verifier import VERIFICATION_DISCLAIMER
from modules.auth import AuthService
from modules.embedding_manager import EmbeddingManager
from modules.ollama_client import OllamaClient
from modules.services import SessionServices, build_session_services
from utils.exceptions import AuthError, IntelliChatError
from utils.helpers import configure_logging, format_bytes, is_valid_session_id, new_id

st.set_page_config(page_title="IntelliChat", page_icon="✦", layout="wide",
                   initial_sidebar_state="expanded")

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("intellichat.app")

MODES = {"general": "Chat", "document": "Documents"}
USER_AVATAR = ":material/person:"
AI_AVATAR = ":material/auto_awesome:"
STATUS_ICON = {"Supported": "✅", "Partially Supported": "🟡", "Not Supported": "❌"}
STATUS_CLASS = {"Supported": "ok", "Partially Supported": "partial", "Not Supported": "bad"}

QUICK_START = {
    "general": [
        (":material/code:", "Write a script",
         "Write a Python function that fetches JSON from an API and handles errors."),
        (":material/lightbulb:", "Explain a concept",
         "Explain how neural networks learn, in simple terms with an example."),
        (":material/bolt:", "Brainstorm ideas",
         "Brainstorm 10 portfolio project ideas for a Generative AI engineer."),
        (":material/checklist:", "Make a plan",
         "Create a 4-week study plan to learn Retrieval-Augmented Generation."),
    ],
    "document": [
        (":material/summarize:", "Summarize",
         "Give a summary of the uploaded documents."),
        (":material/manage_search:", "Find key facts",
         "What are the most important facts and figures in the documents?"),
        (":material/compare_arrows:", "Compare documents",
         "Compare the documents and highlight the key differences."),
        (":material/task_alt:", "Extract action items",
         "List any recommendations, decisions or action items in the documents."),
    ],
}

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600&display=swap');

:root {
  --ic-bg: #FAF8F5; --ic-sidebar: #F6F3EE; --ic-text: #1F1D1A; --ic-muted: #8A8277;
  --ic-border: #E9E3DA; --ic-card: rgba(255,255,255,.72); --ic-accent: #D9774B; --ic-accent-soft: #FBE9DF;
  --ic-hover: rgba(31,29,26,.05); --ic-user: #F1ECE4;
}
html, body, .stApp, [data-testid="stSidebar"], .stMarkdown, button, input, textarea {
  font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}
.stApp, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 620px at 100% 100%, rgba(246,190,150,.45), transparent 62%),
    radial-gradient(700px 500px at 92% 8%, rgba(250,222,200,.35), transparent 60%),
    var(--ic-bg);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
  background: transparent !important;
}
.block-container { max-width: 860px; padding-top: 1.2rem; padding-bottom: 7rem; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: var(--ic-sidebar); border-right: 1px solid var(--ic-border); }
[data-testid="stSidebar"][data-collapsed="false"] { min-width: 272px !important; }
[data-testid="stSidebarUserContent"] { padding-top: .6rem; padding-bottom: 1rem !important; }
.ic-brand { display:flex; align-items:center; gap:.55rem; padding:.1rem .55rem 1rem; }
.ic-mark { width:30px; height:30px; border-radius:9px; display:flex; align-items:center; justify-content:center;
  color:#fff; font-size:.95rem; background: linear-gradient(135deg, #E7895A 0%, #C9603A 100%);
  box-shadow: 0 2px 8px rgba(201,96,58,.30); }
.ic-brand-name { font-weight:700; font-size:1.02rem; letter-spacing:-.01em; color: var(--ic-text); }
.ic-label { font-size:.66rem; font-weight:600; letter-spacing:.09em; text-transform:uppercase;
  color: var(--ic-muted); margin: 1.5rem .55rem .35rem; }
.ic-divider { height:1px; background: var(--ic-border); margin:.7rem .2rem; }
[data-testid="stSidebar"] button[kind="tertiary"] {
  width:100%; justify-content:flex-start; padding:.36rem .55rem; border-radius:8px;
  color: var(--ic-text); font-size:.86rem; min-height:0;
}
[data-testid="stSidebar"] button[kind="tertiary"]:hover { background: var(--ic-hover); color: var(--ic-text); }
[data-testid="stSidebar"] button[kind="tertiary"] p { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .1rem; }
[data-testid="stSidebar"] [data-testid="stTextInput"] { margin: .35rem 0 0; }
[data-testid="stSidebar"] [data-testid="stTextInput"] input { background:#fff; border-radius:8px; font-size:.86rem; }
/* footer pinned to the bottom of the sidebar */
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
  min-height: calc(100vh - 6.5rem); }
[data-testid="stLayoutWrapper"]:has(> .st-key-sb-footer) { margin-top: auto !important; }
.st-key-sb-footer { padding-top: .7rem; border-top: 1px solid var(--ic-border); }
.st-key-sb-footer [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:not(:first-child) {
  flex:0 0 2rem !important; min-width:2rem !important; width:2rem !important; }
.st-key-sb-footer [data-testid="stPopover"] button { padding:.3rem; min-height:0; border:none; background:transparent; }
.st-key-sb-footer [data-testid="stPopover"] button:hover { background: var(--ic-hover); }
.st-key-sb-footer [data-testid="stPopover"] button > div > div:last-child { display:none; }
.ic-model { display:flex; align-items:center; gap:.45rem; font-size:.76rem; color: var(--ic-muted);
  padding: 0 .55rem .55rem; }
.ic-model b { color: var(--ic-text); font-weight:600; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { flex-wrap:nowrap !important; gap:.3rem; align-items:center; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
  flex:1 1 auto !important; min-width:0 !important; width:auto !important; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {
  flex:0 0 2rem !important; min-width:2rem !important; width:2rem !important; }
.ic-doc { display:flex; gap:.5rem; align-items:flex-start; padding:.3rem .55rem; font-size:.83rem; line-height:1.25; }
.ic-doc .ic-doc-icon { color: var(--ic-accent); }
.ic-doc b { font-weight:600; word-break:break-word; }
.ic-doc small { color: var(--ic-muted); font-size:.72rem; }
.ic-empty { color: #A59E94; font-size:.8rem; line-height:1.45; padding:.1rem .55rem; }
.ic-status { display:flex; gap:.55rem; align-items:center; padding:.6rem .7rem; border:1px solid var(--ic-border);
  border-radius:10px; background: rgba(255,255,255,.6); font-size:.8rem; margin-top:.8rem; }
.ic-dot { width:8px; height:8px; border-radius:50%; flex:none; }
.ic-dot.on { background:#22A06B; box-shadow:0 0 0 3px rgba(34,160,107,.15); }
.ic-dot.off { background:#D9534F; box-shadow:0 0 0 3px rgba(217,83,79,.15); }
.ic-status small { color: var(--ic-muted); display:block; font-size:.7rem; }

/* ---------- top bar ---------- */
[data-testid="stSegmentedControl"] button { font-size:.82rem; }

/* ---------- home ---------- */
.ic-home-spacer { height: 9vh; }
.ic-pill-row { text-align:center; margin-bottom:.9rem; }
.ic-pill { display:inline-flex; align-items:center; gap:.4rem; padding:.22rem .7rem; border-radius:999px;
  font-size:.74rem; background: rgba(255,255,255,.75); border:1px solid var(--ic-border); color: var(--ic-muted); }
.ic-pill b { color: var(--ic-accent); font-weight:600; }
.ic-greeting { font-family:'Space Grotesk', 'Inter', sans-serif; font-weight:500; font-size:2.75rem;
  letter-spacing:-.02em; text-align:center; color: var(--ic-text); margin: 0 0 1.6rem; line-height:1.15; }
.ic-hint { text-align:center; color: var(--ic-muted); font-size:.78rem; margin:.55rem 0 0; }
.ic-qs-label { font-size:.66rem; font-weight:600; letter-spacing:.09em; text-transform:uppercase;
  color: var(--ic-muted); margin: 2.1rem 0 .6rem .1rem; }
[class*="st-key-qs-"] button {
  width:100%; min-height:88px; align-items:flex-start; justify-content:flex-start; text-align:left;
  padding:.85rem 1rem; border-radius:14px; background: var(--ic-card); border:1px solid var(--ic-border);
  box-shadow: 0 1px 2px rgba(31,29,26,.03); transition: all .15s ease;
}
[class*="st-key-qs-"] button:hover { border-color:#E2C9B8; background:#fff; color: var(--ic-text);
  box-shadow: 0 4px 14px rgba(201,96,58,.08); }
[class*="st-key-qs-"] button p { font-size:.8rem; color: var(--ic-muted); line-height:1.4; margin:0; white-space:normal; }
[class*="st-key-qs-"] button p strong { color: var(--ic-text); font-size:.86rem; font-weight:600; }
[class*="st-key-qs-"] button [data-testid="stIconMaterial"] { color: var(--ic-accent); background: var(--ic-accent-soft);
  border-radius:7px; padding:4px; font-size:1.05rem; margin-right:.35rem; }

/* ---------- composer ---------- */
[data-testid="stChatInput"] { border-radius:16px !important; background:#fff !important;
  border:1px solid var(--ic-border) !important; box-shadow: 0 6px 24px rgba(31,29,26,.06) !important; }
[data-testid="stChatInput"] > div { background: transparent !important; }
[data-testid="stChatInput"]:focus-within { border-color:#E2B79F !important; }
[data-testid="stChatInput"] textarea { font-size:.95rem; }

/* ---------- messages ---------- */
[data-testid="stChatMessage"] { background: transparent; padding: .5rem .2rem; gap: .8rem; }
[data-testid="stChatMessage"]:has(.ic-user-msg) {
  background: var(--ic-user); border-radius: 14px; padding: .65rem .9rem; }
[data-testid="stChatMessage"] [data-testid="stChatMessageAvatarCustom"] { border-radius: 8px; }
[data-testid="stChatMessage"]:has(.ic-ai-msg) [data-testid="stChatMessageAvatarCustom"] {
  background: linear-gradient(135deg, #E7895A, #C9603A); color:#fff; }
[data-testid="stElementContainer"]:has(.ic-marker) { display:none; }
[data-testid="stChatMessageContent"] h1 { font-size:1.4rem; font-weight:650; margin:.6rem 0 .4rem; }
[data-testid="stChatMessageContent"] h2 { font-size:1.2rem; font-weight:650; margin:.6rem 0 .35rem; }
[data-testid="stChatMessageContent"] h3, [data-testid="stChatMessageContent"] h4 {
  font-size:1.03rem; font-weight:650; margin:.5rem 0 .3rem; }
[data-testid="stChatMessageContent"] p, [data-testid="stChatMessageContent"] li { font-size:.95rem; line-height:1.6; }
.ic-chips { display:flex; flex-wrap:wrap; gap:.35rem; margin-top:.4rem; }
.ic-chip { display:inline-flex; align-items:center; gap:.3rem; font-size:.75rem; padding:.18rem .55rem;
  border-radius:8px; background:#fff; border:1px solid var(--ic-border); }
.ic-banner { border:1px solid #F0D9B5; background:#FFF7EA; color:#7A5418; border-radius:12px;
  padding:.65rem .9rem; font-size:.84rem; margin-bottom:.8rem; }
.ic-badge { display:inline-block; padding:.18rem .65rem; border-radius:999px; font-size:.76rem; font-weight:600; }
.ic-badge.ok { background:rgba(34,160,107,.12); color:#16784F; }
.ic-badge.partial { background:rgba(230,170,60,.18); color:#8A5A00; }
.ic-badge.bad { background:rgba(214,48,49,.12); color:#B02A2A; }
.ic-source { font-size:.84rem; padding:.45rem .65rem; border-left:3px solid var(--ic-accent);
  background: rgba(217,119,75,.06); border-radius:6px; margin-bottom:.4rem; }
.ic-source small { color: var(--ic-muted); }
.ic-meta { color: var(--ic-muted); font-size:.76rem; }

/* ---------- account ---------- */
.ic-user { display:flex; align-items:center; gap:.6rem; padding:.15rem .35rem; min-width:0; }
.ic-user-text { min-width:0; overflow:hidden; }
.ic-user-text b, .ic-user-text small { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ic-avatar { width:30px; height:30px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  background: var(--ic-accent-soft); color: var(--ic-accent); font-weight:700; font-size:.85rem; flex:none; }
.ic-user b { font-size:.85rem; display:block; line-height:1.25; }
.ic-user small { color: var(--ic-muted); font-size:.72rem; display:block; }
.ic-auth-brand { display:flex; justify-content:center; margin-bottom:.6rem; }
.ic-auth-brand .ic-mark { width:38px; height:38px; border-radius:11px; font-size:1.1rem; }
.ic-auth-title { font-family:'Space Grotesk','Inter',sans-serif; font-weight:500; font-size:1.7rem; white-space:nowrap; margin-top:.5rem !important;
  letter-spacing:-.02em; text-align:center; margin:0 0 .3rem; color: var(--ic-text); }
.ic-auth-sub { text-align:center; color: var(--ic-muted); font-size:.88rem; margin-bottom:.9rem; }
[data-testid='stForm'] [data-testid='stVerticalBlock'] { gap:.55rem; }
[data-testid="stForm"] { background:#fff; border:1px solid var(--ic-border) !important; border-radius:16px;
  padding:1.1rem 1.3rem .7rem; box-shadow: 0 6px 24px rgba(31,29,26,.06); }
[data-testid="stForm"] [data-testid="stFormSubmitButton"] button { width:100%; background: var(--ic-accent);
  border-color: var(--ic-accent); color:#fff; font-weight:600; padding:.55rem; border-radius:10px; }
[data-testid="stForm"] [data-testid="stFormSubmitButton"] button:hover { background:#C9603A; border-color:#C9603A; color:#fff; }
</style>
"""


# ---------------------------------------------------------------------------
# Shared resources and per-session state
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_database(path: str) -> DatabaseManager:
    return DatabaseManager(path)


@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str) -> EmbeddingManager:
    # The model weights are shared across sessions; document data never is.
    return EmbeddingManager(model_name)


@st.cache_resource(show_spinner=False)
def warm_up_local_model(model: str, base_url: str) -> None:
    """Start loading the Ollama model in the background once per app process."""
    import threading

    warm_up = getattr(OllamaClient(settings), "warm_up", None)
    if callable(warm_up):
        threading.Thread(target=warm_up, daemon=True).start()


@st.cache_resource(show_spinner=False)
def get_auth(db_path: str) -> AuthService:
    return AuthService(get_database(db_path), session_days=settings.login_session_days,
                       max_attempts=settings.max_login_attempts, lockout_minutes=settings.lockout_minutes)


def current_user():
    """The logged-in user, or None. The login token is kept in the URL so a refresh keeps you logged in."""
    auth = get_auth(str(settings.database_path))
    token = st.session_state.get("auth_token") or st.query_params.get("auth")
    user = auth.user_for_token(token)
    if user is None:
        st.session_state.pop("auth_token", None)
        return None
    st.session_state["auth_token"] = token
    if st.query_params.get("auth") != token:
        st.query_params["auth"] = token
    if "sid" in st.query_params:
        del st.query_params["sid"]
    return user


def finish_login(token: str) -> None:
    for key in ("services", "services_fingerprint", "conversation_id", "mode", "llm_status"):
        st.session_state.pop(key, None)
    st.session_state["auth_token"] = token
    st.query_params.clear()
    st.query_params["auth"] = token
    st.rerun()


def log_out() -> None:
    get_auth(str(settings.database_path)).log_out(st.session_state.get("auth_token"))
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.query_params.clear()
    st.rerun()


def render_auth_page() -> None:
    """Log in / sign up screen shown before the app when accounts are enabled."""
    st.markdown("<style>[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'],"
                "[data-testid='stExpandSidebarButton'] { display:none !important; }"
                ".block-container { max-width: 520px !important; margin: 0 auto; padding-top: 5vh !important; }"
                "</style>", unsafe_allow_html=True)
    with st.container():  # single centered column (the page itself is narrowed above)
        st.markdown("<div class='ic-auth-brand'><div class='ic-mark'>✦</div></div>", unsafe_allow_html=True)
        mode = st.segmented_control("Account", ["Log in", "Sign up"], default="Log in", key="auth-mode",
                                    label_visibility="collapsed", width="stretch") or "Log in"
        title, sub_text = (("Welcome back", "Log in to IntelliChat") if mode == "Log in" else
                           ("Create account", "Sign up to get started"))
        st.markdown(f"<div class='ic-auth-title'>{title}</div><div class='ic-auth-sub'>{sub_text}</div>",
                    unsafe_allow_html=True)
        auth = get_auth(str(settings.database_path))
        if mode == "Log in":
            with st.form("login-form", border=False):
                username = st.text_input("Username", key="login-username", autocomplete="username")
                password = st.text_input("Password", type="password", key="login-password",
                                         autocomplete="current-password")
                submitted = st.form_submit_button("Log in", width="stretch")
            if submitted:
                try:
                    finish_login(auth.log_in(username, password).token)
                except AuthError as exc:
                    st.error(exc.user_message, icon=":material/error:")
        else:
            with st.form("signup-form", border=False):
                left, right = st.columns(2)
                name = left.text_input("Your name", key="signup-name", autocomplete="name")
                username = right.text_input("Username", key="signup-username", autocomplete="username",
                                            help="3–32 characters: letters, numbers, dots, dashes or underscores.")
                left, right = st.columns(2)
                password = left.text_input("Password", type="password", key="signup-password",
                                           autocomplete="new-password",
                                           help="At least 8 characters, with a letter and a number.")
                confirm = right.text_input("Confirm password", type="password", key="signup-confirm",
                                           autocomplete="new-password")
                submitted = st.form_submit_button("Create account", width="stretch")
            if submitted:
                try:
                    finish_login(auth.sign_up(username, password, confirm, name).token)
                except AuthError as exc:
                    st.error(exc.user_message, icon=":material/error:")


def get_session_id() -> str:
    """Data scope: the logged-in user's id, or (accounts disabled) an id kept in the URL."""
    user = st.session_state.get("user")
    if user is not None:
        st.session_state["session_id"] = user.id
        return user.id
    sid = st.query_params.get("sid")
    if not is_valid_session_id(sid):
        sid = st.session_state.get("session_id") or new_id()
        st.query_params["sid"] = sid
    st.session_state["session_id"] = sid
    return sid


def get_services() -> SessionServices:
    sid = get_session_id()
    services = st.session_state.get("services")
    fingerprint = settings.model_dump_json()
    # Rebuild when the session changes or .env was edited (new key/model).
    if (services is None or services.session_id != sid
            or st.session_state.get("services_fingerprint") != fingerprint):
        db = get_database(str(settings.database_path))
        if services is None or services.session_id != sid:
            st.session_state.pop("conversation_id", None)  # different session: start fresh
        services = build_session_services(settings, db, sid, embedder=get_embedder(settings.embedding_model))
        st.session_state["services"] = services
        st.session_state["services_fingerprint"] = fingerprint
    return services


def llm_status(svc: SessionServices) -> tuple[bool, str]:
    """Backend health (e.g. is Ollama running?), cached for a few seconds per session."""
    cached = st.session_state.get("llm_status")
    key = (settings.llm_provider, settings.model_name, settings.ollama_base_url, settings.has_api_key)
    if cached and cached[0] == key and time.monotonic() - cached[1] < 10:
        return cached[2]
    result = svc.llm.check_status()
    st.session_state["llm_status"] = (key, time.monotonic(), result)
    return result


def current_conversation_id(svc: SessionServices) -> str:
    cid = st.session_state.get("conversation_id")
    if cid and svc.memory.get_conversation(cid):
        return cid
    conversations = svc.memory.list_conversations()
    # Reuse an empty conversation instead of piling up blank ones.
    reusable = next((c for c in conversations if not svc.memory.get_messages(c.id)), None)
    conv = reusable or svc.memory.new_conversation(st.session_state.get("mode", "general"))
    st.session_state["conversation_id"] = conv.id
    st.session_state.setdefault("mode", conv.mode)
    return conv.id


def start_new_chat(svc: SessionServices) -> None:
    st.session_state.pop("conversation_id", None)
    current_conversation_id(svc)


def greeting() -> str:
    hour = datetime.now().hour
    part = "morning" if 5 <= hour < 12 else "afternoon" if 12 <= hour < 17 else "evening"
    user = st.session_state.get("user")
    name = (user.display_name if user is not None else settings.user_display_name).strip()
    return f"Good {part}, {html.escape(name)}" if name else f"Good {part}"


def model_label() -> str:
    if settings.llm_provider == "ollama":
        return f"{settings.ollama_model} · Local"
    return settings.claude_model


# ---------------------------------------------------------------------------
# Message rendering
# ---------------------------------------------------------------------------
USER_MARKER = "<span class='ic-marker ic-user-msg'></span>"
AI_MARKER = "<span class='ic-marker ic-ai-msg'></span>"


def mark(marker: str) -> None:
    """Hidden element that lets the CSS style user and assistant bubbles differently."""
    st.markdown(marker, unsafe_allow_html=True)


def render_attachment_chips(names: list[str]) -> None:
    if names:
        chips = "".join(f"<span class='ic-chip'>📄 {html.escape(n)}</span>" for n in names)
        st.markdown(f"<div class='ic-chips'>{chips}</div>", unsafe_allow_html=True)


def render_sources(meta: dict) -> None:
    sources = meta.get("sources") or []
    retrieved = meta.get("retrieved") or []
    rewritten = meta.get("rewritten_question")
    if rewritten and rewritten.strip() != (meta.get("original_question") or "").strip():
        st.caption(f"🔎 Searched documents for: *{rewritten}*")
    for name in meta.get("documents_without_results") or []:
        st.info(f"No relevant content was found in **{name}** for this question.", icon=":material/search_off:")
    if meta.get("invalid_citations"):
        st.caption("⚠️ The model referenced sources that were not provided; those references were removed.")
    shown = sources or retrieved
    if not shown:
        return
    label = f"Sources · {len(sources)} cited" if sources else f"Retrieved excerpts · {len(retrieved)} (none cited)"
    with st.expander(label, icon=":material/menu_book:"):
        for s in shown:
            excerpt = html.escape(s["excerpt"][:320] + ("…" if len(s["excerpt"]) > 320 else ""))
            st.markdown(
                f"<div class='ic-source'><b>[{s['label']}]</b> {html.escape(s['document_name'])} "
                f"— page {s['page_number']}<br><small>{excerpt}</small></div>",
                unsafe_allow_html=True,
            )


def render_verification(meta: dict) -> None:
    if meta.get("verification_error"):
        st.caption(f"⚠️ Answer verification unavailable: {meta['verification_error']}")
        return
    ver = meta.get("verification")
    if not ver:
        return
    overall = ver.get("overall_status", "Partially Supported")
    claims = ver.get("claims") or []
    counts = {k: sum(1 for c in claims if c["status"] == k) for k in STATUS_ICON}
    summary = " · ".join(f"{STATUS_ICON[k]} {v} {k.lower()}" for k, v in counts.items() if v)
    st.markdown(
        f"<span class='ic-badge {STATUS_CLASS.get(overall, 'partial')}'>Evidence check: {overall}</span>"
        f" &nbsp;<span class='ic-meta'>{summary}</span>",
        unsafe_allow_html=True,
    )
    unsupported = [c for c in claims if c["status"] == "Not Supported"]
    if unsupported:
        st.warning("Some statements could not be verified against the documents and should not be treated "
                   "as established facts:\n\n" + "\n".join(f"- {c['claim']}" for c in unsupported))
    if claims:
        with st.expander("Claim-by-claim verification", icon=":material/fact_check:"):
            for c in claims:
                evidence = ", ".join(c.get("evidence") or []) or "none"
                st.markdown(f"{STATUS_ICON[c['status']]} **{c['status']}** — {c['claim']}  \n"
                            f"<small>Evidence: {evidence}. {html.escape(c.get('explanation', ''))}</small>",
                            unsafe_allow_html=True)
            st.caption(VERIFICATION_DISCLAIMER)


def render_assistant_extras(meta: dict) -> None:
    for line in meta.get("ingested") or []:
        st.caption(line)
    if meta.get("type") == "rag":
        render_sources(meta)
        render_verification(meta)


def render_message(m) -> None:
    with st.chat_message(m.role, avatar=USER_AVATAR if m.role == "user" else AI_AVATAR):
        mark(USER_MARKER if m.role == "user" else AI_MARKER)
        st.markdown(m.content)
        if m.role == "user":
            render_attachment_chips(m.metadata.get("attachments") or [])
        else:
            render_assistant_extras(m.metadata)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(svc: SessionServices, cid: str, status_ok: bool, status_msg: str) -> None:
    with st.sidebar:
        st.markdown("<div class='ic-brand'><div class='ic-mark'>✦</div>"
                    "<div class='ic-brand-name'>IntelliChat</div></div>", unsafe_allow_html=True)
        if st.button("New chat", icon=":material/add:", type="tertiary", key="nav-new"):
            start_new_chat(svc)
            st.rerun()
        query = st.text_input("Search chats", placeholder="Search chats", key="chat-search",
                              label_visibility="collapsed", icon=":material/search:")

        conversations = [c for c in svc.memory.list_conversations()
                         if c.id == cid or svc.memory.get_messages(c.id)]
        if query.strip():
            conversations = [c for c in conversations if query.strip().lower() in c.title.lower()]
        st.markdown("<div class='ic-label'>Recents</div>", unsafe_allow_html=True)
        shown = [c for c in conversations[:25] if c.title != "New conversation" or c.id != cid]
        if not shown:
            st.markdown("<div class='ic-empty'>No chats yet.</div>", unsafe_allow_html=True)
        for conv in shown:
            icon = ":material/description:" if conv.mode == "document" else ":material/chat_bubble:"
            c1, c2 = st.columns([1, 1])
            if c1.button(conv.title, key=f"conv-{conv.id}", icon=icon, type="tertiary",
                         help=f"Last updated {conv.updated_at.replace('T', ' ')[:16]} UTC"):
                st.session_state["conversation_id"] = conv.id
                st.session_state["mode"] = conv.mode
                st.rerun()
            if c2.button("", key=f"del-{conv.id}", icon=":material/delete:", type="tertiary",
                         help="Delete this chat"):
                svc.memory.delete_conversation(conv.id)
                if conv.id == cid:
                    st.session_state.pop("conversation_id", None)
                st.rerun()

        docs = svc.documents.list_documents()
        st.markdown(f"<div class='ic-label'>Documents · {len(docs)}</div>", unsafe_allow_html=True)
        if not docs:
            st.markdown("<div class='ic-empty'>Attach PDFs with + in the message bar.</div>",
                        unsafe_allow_html=True)
        for d in docs:
            c1, c2 = st.columns([1, 1])
            c1.markdown(
                f"<div class='ic-doc'><span class='ic-doc-icon'>▤</span><div><b>{html.escape(d.filename)}</b><br>"
                f"<small>{d.page_count} pages · {format_bytes(d.size_bytes)}</small></div></div>",
                unsafe_allow_html=True)
            if c2.button("", key=f"rm-{d.id}", icon=":material/close:", type="tertiary",
                         help=f"Remove {d.filename}"):
                svc.documents.remove(d.id)
                st.toast(f"Removed {d.filename}", icon=":material/delete:")
                st.rerun()

        with st.container(key="sb-footer"):
            dot = "on" if status_ok else "off"
            st.markdown(
                f"<div class='ic-model'><span class='ic-dot {dot}'></span><b>{html.escape(model_label())}</b>"
                f"<span>· {'Ready' if status_ok else 'Not ready'}</span></div>", unsafe_allow_html=True)
            user = st.session_state.get("user")
            who, about_col, logout_col = st.columns([1, 1, 1], vertical_alignment="center")
            if user is not None:
                initial = html.escape((user.display_name or user.username)[:1].upper())
                who.markdown(f"<div class='ic-user'><div class='ic-avatar'>{initial}</div><div class='ic-user-text'>"
                             f"<b>{html.escape(user.display_name)}</b><small>@{html.escape(user.username)}</small>"
                             "</div></div>", unsafe_allow_html=True)
            else:
                who.markdown("<div class='ic-user-text'><small>Local session</small></div>", unsafe_allow_html=True)
            with about_col.popover("", icon=":material/info:", help="About IntelliChat", type="tertiary"):
                st.markdown(
                    f"""
**AI backend:** {settings.provider_label}
**Model:** `{settings.model_name}`
**Status:** {"✅" if status_ok else "❌"} {status_msg}
**Embeddings:** `{settings.embedding_model.split('/')[-1]}`
**Retrieval:** FAISS + BM25 → RRF (top {settings.final_top_k})
**Verification:** {"on" if settings.enable_verification else "off"}

Switch backends with `LLM_PROVIDER=claude` or `LLM_PROVIDER=ollama` in `.env`.
"""
                )
            if user is not None and logout_col.button("", icon=":material/logout:", type="tertiary",
                                                      key="nav-logout", help="Log out"):
                log_out()


# ---------------------------------------------------------------------------
# Top bar, home screen
# ---------------------------------------------------------------------------
def render_top_bar(svc: SessionServices, cid: str, has_messages: bool) -> str:
    left, middle, right = st.columns([1, 1, 1], vertical_alignment="center")
    current = st.session_state.get("mode", "general")
    with middle:
        chosen = st.segmented_control("Mode", list(MODES), format_func=MODES.get, default=current,
                                      key=f"mode-switch-{current}", label_visibility="collapsed",
                                      width="stretch")
    if chosen and chosen != current:
        st.session_state["mode"] = chosen
        st.rerun()
    if has_messages:
        with right:
            _, menu = st.columns([3, 1])
            with menu.popover("", icon=":material/more_horiz:", help="Chat options"):
                if st.button("Clear this chat", icon=":material/mop:", type="tertiary"):
                    svc.memory.clear(cid)
                    st.rerun()
                if st.button("Delete this chat", icon=":material/delete:", type="tertiary"):
                    svc.memory.delete_conversation(cid)
                    st.session_state.pop("conversation_id", None)
                    st.rerun()
    return st.session_state.get("mode", "general")


def render_status_banner(status_ok: bool, status_msg: str) -> None:
    if status_ok:
        return
    title = "Local model not ready." if settings.llm_provider == "ollama" else "Claude API key not configured."
    st.markdown(f"<div class='ic-banner'><b>{title}</b> {html.escape(status_msg)} "
                "Document upload and indexing still work in the meantime.</div>", unsafe_allow_html=True)


def render_home(mode: str, doc_count: int):
    """Greeting, composer and quick-start cards. Returns the composer value, if submitted."""
    st.markdown("<div class='ic-home-spacer'></div>", unsafe_allow_html=True)
    pill = "Document chat" if mode == "document" else "Chat"
    st.markdown(f"<div class='ic-pill-row'><span class='ic-pill'>{html.escape(model_label())} · <b>{pill}</b>"
                "</span></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ic-greeting'>{greeting()}</div>", unsafe_allow_html=True)
    with st.container():
        value = composer(mode)
    hint = ("📎 Attach PDFs and ask for a summary, specific facts with page citations, or a comparison."
            if mode == "document" or not doc_count else
            f"📎 {doc_count} document(s) ready — switch to Documents to ask about them, or attach more.")
    st.markdown(f"<div class='ic-hint'>{hint}</div>", unsafe_allow_html=True)

    st.markdown("<div class='ic-qs-label'>Quick start</div>", unsafe_allow_html=True)
    cards = QUICK_START[mode]
    for row in range(0, len(cards), 2):
        cols = st.columns(2)
        for col, (index, (icon, title, prompt)) in zip(cols, enumerate(cards[row:row + 2], start=row)):
            if col.button(f"**{title}**  \n{prompt}", key=f"qs-{mode}-{index}", icon=icon):
                if mode == "document" and not doc_count:
                    st.toast("Attach a PDF with the 📎 button first.", icon=":material/attach_file:")
                else:
                    st.session_state["pending_prompt"] = prompt
                    st.rerun()
    return value


def composer(mode: str):
    placeholder = ("Ask about your documents, or attach PDFs…" if mode == "document"
                   else "How can I help you today?")
    return st.chat_input(placeholder, key="composer", accept_file="multiple", file_type=["pdf"],
                         max_upload_size=settings.max_upload_mb)


# ---------------------------------------------------------------------------
# Handling a submitted message
# ---------------------------------------------------------------------------
def with_thinking_indicator(chunks):
    """Show a waiting message until the first words of the reply arrive."""
    note = st.empty()
    wait_text = "⏳ _Thinking…_"
    if settings.llm_provider == "ollama":
        wait_text += "<br><small>The local model can take up to a minute the first time it loads.</small>"
    note.markdown(wait_text, unsafe_allow_html=True)
    try:
        for i, chunk in enumerate(chunks):
            if i == 0:
                note.empty()
            yield chunk
    finally:
        note.empty()


def ingest_attachments(svc: SessionServices, files) -> tuple[list, list[str], list[str]]:
    """Process attached PDFs inside the assistant bubble. Returns (records, notes, errors)."""
    records, notes, errors = [], [], []
    label = f"Reading {len(files)} document{'s' if len(files) != 1 else ''}…"
    with st.status(label, expanded=True) as status:
        for f in files:
            st.write(f"Processing **{html.escape(f.name)}** …")
            result = svc.documents.ingest(f.name, f.getvalue())
            if result.ok and result.record is not None:
                records.append(result.record)
                r = result.record
                notes.append(f"📎 {'Already added' if result.duplicate else 'Added'} {r.filename} "
                             f"({r.page_count} pages)")
                for w in result.warnings:
                    notes.append(f"⚠️ {w}")
            else:
                errors.append(result.message)
                st.write(f"❌ {result.message}")
        state = "error" if not records else "complete"
        status.update(label=f"Read {len(records)} of {len(files)} document(s)", state=state, expanded=False)
    return records, notes, errors


def handle_submission(svc: SessionServices, cid: str, value, mode: str) -> None:
    """Handle text and/or attached PDFs sent from the composer."""
    if isinstance(value, str):
        text, files = value, []
    else:
        text, files = (value.text or ""), list(value.files or [])
    names = [f.name for f in files]
    if files:
        mode = "document"  # attachments always switch this chat to document mode
        st.session_state["mode"] = "document"
    try:
        text = svc.router.submit_user_message(cid, text, mode, attachments=names or None)
    except IntelliChatError as exc:
        st.toast(exc.user_message, icon=":material/warning:")
        return

    with st.chat_message("user", avatar=USER_AVATAR):
        mark(USER_MARKER)
        st.markdown(text)
        render_attachment_chips(names)

    with st.chat_message("assistant", avatar=AI_AVATAR):
        mark(AI_MARKER)
        try:
            records, notes = [], []
            if files:
                records, notes, errors = ingest_attachments(svc, files)
                if not records:
                    msg = "I couldn't read the attached file(s):\n\n" + "\n".join(f"- {e}" for e in errors)
                    svc.memory.add_assistant_message(cid, msg, {"type": "notice"})
                    st.markdown(msg)
                    return
                notes += [f"❌ {e}" for e in errors]
                if text.startswith("Uploaded ") and text == "Uploaded " + ", ".join(names):
                    msg = (f"Got it, I've read **{', '.join(r.filename for r in records)}**. "
                           "What would you like to know? You can ask for a summary, specific facts, "
                           "or a comparison.")
                    svc.memory.add_assistant_message(cid, msg, {"type": "notice", "ingested": notes})
                    st.markdown(msg)
                    st.rerun()

            if mode == "general":
                st.write_stream(with_thinking_indicator(svc.router.stream_general_reply(cid)))
            else:
                docs = svc.documents.list_documents()
                if not docs:
                    msg = "Please attach at least one PDF with the 📎 button before asking document questions."
                    svc.memory.add_assistant_message(cid, msg, {"type": "notice"})
                    st.info(msg)
                    return
                with st.spinner("Reading your documents and writing an answer…"):
                    result = svc.router.document_reply(cid, text, docs, focus_documents=records or None)
                if notes:  # keep a record of what was attached alongside the saved answer
                    last = svc.memory.get_messages(cid)[-1]
                    svc.memory.update_metadata(last.id, dict(last.metadata, ingested=notes))
                st.markdown(result.answer)
                render_assistant_extras(dict(result.to_metadata(), ingested=notes))
        except IntelliChatError as exc:
            st.error(exc.user_message, icon=":material/error:")
            return
        except Exception:  # noqa: BLE001 - never show a stack trace to users
            logger.exception("Unexpected error while answering")
            st.error("An unexpected error occurred. Please try again.", icon=":material/error:")
            return
    st.rerun()  # refresh sidebar titles and persisted history


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    if settings.auth_enabled:
        user = current_user()
        if user is None:
            st.session_state.pop("user", None)
            render_auth_page()
            st.stop()
        st.session_state["user"] = user
    else:
        st.session_state.pop("user", None)
    try:
        svc = get_services()
        cid = current_conversation_id(svc)
    except IntelliChatError as exc:
        st.error(exc.user_message)
        st.stop()

    status_ok, status_msg = llm_status(svc)
    if status_ok and settings.llm_provider == "ollama":
        warm_up_local_model(settings.ollama_model, settings.ollama_base_url)

    render_sidebar(svc, cid, status_ok, status_msg)
    messages = svc.memory.get_messages(cid)
    mode = render_top_bar(svc, cid, bool(messages))
    render_status_banner(status_ok, status_msg)

    home = None
    if messages:
        for m in messages:
            render_message(m)
        value = composer(mode)
    else:
        home = st.empty()
        with home.container():
            value = render_home(mode, len(svc.documents.list_documents()))

    pending = st.session_state.pop("pending_prompt", None)
    value = value or pending
    if value:
        if home is not None:
            home.empty()  # switch from the welcome screen to the conversation view
        handle_submission(svc, cid, value, mode)


main()
