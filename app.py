import os
import json
import time
import uuid
import base64
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from streamlit.runtime.uploaded_file_manager import UploadedFile
######
# -------------------------
# Config
# -------------------------
APP_TITLE = "Local Chat (Streamlit)"
ALLOWED_IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "webp", "gif", "bmp")
QWEN_IMAGE_MODEL = "qwen3.5-plus"
DATA_DIR = Path("chat_data")
DATA_DIR.mkdir(exist_ok=True) 

# Centralized env file: /Users/yipeng/Documents/coding/.env
ROOT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ROOT_ENV_FILE)
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
qwen_api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")

deepseek_client = OpenAI(
    api_key=deepseek_api_key,
    base_url="https://api.deepseek.com",
)
qwen_client = (
    OpenAI(api_key=qwen_api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    if qwen_api_key
    else None
)

# -------------------------
# Helpers: storage
# -------------------------
def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def chat_path(chat_id: str) -> Path:
    return DATA_DIR / f"{chat_id}.json"

def list_chats():
    chats = []
    for p in sorted(DATA_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            chats.append({
                "id": data.get("id", p.stem),
                "title": data.get("title", "Untitled"),
                "updated_at": data.get("updated_at", ""),
                "path": str(p),
            })
        except Exception:
            continue
    return chats

def load_chat(chat_id: str):
    p = chat_path(chat_id)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))

def save_chat(chat_obj: dict):
    chat_obj["updated_at"] = now_str()
    p = chat_path(chat_obj["id"])
    p.write_text(json.dumps(chat_obj, ensure_ascii=False, indent=2), encoding="utf-8")

def new_chat(title="New chat"):
    chat_id = str(uuid.uuid4())[:8]
    chat_obj = {
        "id": chat_id,
        "title": title,
        "chat_mode": "deepseek",
        "has_image_context": False,
        "created_at": now_str(),
        "updated_at": now_str(),
        "messages": [
            # You can keep or remove the system message
            {"role": "system", "content": "You are a helpful assistant."}
        ],
    }
    save_chat(chat_obj)
    return chat_obj

def autoset_title(chat_obj: dict):
    # A simple title rule: first user message snippet
    for m in chat_obj["messages"]:
        if m["role"] == "user":
            s = extract_text_from_content(m["content"]).strip().replace("\n", " ")
            chat_obj["title"] = (s[:28] + "…") if len(s) > 28 else (s or "New chat")
            return


def ensure_chat_mode_fields(chat_obj: dict):
    if "chat_mode" not in chat_obj:
        chat_obj["chat_mode"] = "deepseek"
    if "has_image_context" not in chat_obj:
        chat_obj["has_image_context"] = False


def extract_text_from_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = str(content.get("text", ""))
        # assistant messages from external model may store as dict with source metadata.
        if content.get("source"):
            return text
        return text
    return str(content)


def validate_image_file(uploaded_file: UploadedFile) -> bool:
    suffix = Path(uploaded_file.name).suffix.lower().lstrip(".")
    return suffix in ALLOWED_IMAGE_EXTENSIONS


def uploaded_image_to_record(uploaded_file: UploadedFile):
    mime_type = uploaded_file.type or "image/jpeg"
    encoded = base64.b64encode(uploaded_file.getvalue()).decode("ascii")
    return {"name": uploaded_file.name, "mime_type": mime_type, "data_base64": encoded}


def build_user_content(text: str, uploaded_files: list[UploadedFile]):
    clean_text = text.strip()
    if not uploaded_files:
        return clean_text
    images = [uploaded_image_to_record(f) for f in uploaded_files]
    return {"text": clean_text, "images": images}


def image_record_to_data_url(image_record: dict):
    mime_type = image_record.get("mime_type", "image/jpeg")
    data_base64 = image_record.get("data_base64", "")
    return f"data:{mime_type};base64,{data_base64}"


def generate_image_summary_with_qwen(image_records: list[dict], user_text: str) -> str:
    if not qwen_client:
        return ""
    question = user_text.strip()
    if not question:
        question = "请描述这张图片的主要内容。"
    content_parts = [
        {
            "type": "text",
            "text": (
                "你是图片问答助手。请结合图片和用户问题作答，"
                "回答要客观、精炼，优先回答问题，再补充关键视觉细节；不要编造。\n"
                f"用户问题：{question}"
            ),
        }
    ]
    for image_record in image_records:
        content_parts.append(
            {"type": "image_url", "image_url": {"url": image_record_to_data_url(image_record)}}
        )
    resp = qwen_client.chat.completions.create(
        model=QWEN_IMAGE_MODEL,
        messages=[{"role": "user", "content": content_parts}],
        temperature=0.2,
        stream=False,
    )
    return (resp.choices[0].message.content or "").strip()


def build_text_messages(messages):
    out = []
    for m in messages:
        if m["role"] not in ("system", "user", "assistant"):
            continue
        out.append({"role": m["role"], "content": extract_text_from_content(m["content"])})
    return out


def generate_text_reply_with_qwen(messages: list[dict]) -> str:
    if not qwen_client:
        return ""
    resp = qwen_client.chat.completions.create(
        model=QWEN_IMAGE_MODEL,
        messages=build_text_messages(messages),
        temperature=0.3,
        stream=False,
    )
    return (resp.choices[0].message.content or "").strip()


def render_message_content(content):
    if isinstance(content, str):
        st.markdown(content)
        return

    if isinstance(content, dict):
        text = str(content.get("text", "")).strip()
        if text:
            st.markdown(text)
        source = str(content.get("source", "")).strip()
        if source:
            st.caption(f"External AI: {source}")

        for img in content.get("images", []):
            data_base64 = img.get("data_base64", "")
            mime_type = img.get("mime_type", "image/jpeg")
            name = img.get("name", "image")
            if not data_base64:
                continue
            image_col, _ = st.columns([0.3, 0.7], vertical_alignment="top")
            with image_col:
                st.image(f"data:{mime_type};base64,{data_base64}", caption=name, use_container_width=True)
        return

    st.markdown(str(content))

# -------------------------
# Streamlit page
# -------------------------
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="💬",
    layout="wide",
)

# -------------------------
# Session state
# -------------------------
if "chat_id" not in st.session_state:
    # If there are existing chats, open the most recent; else create one
    existing = list_chats()
    if existing:
        st.session_state.chat_id = existing[0]["id"]
    else:
        st.session_state.chat_id = new_chat()["id"]

if "model" not in st.session_state:
    st.session_state.model = "deepseek-chat"  # choose a model available to your account
if "temperature" not in st.session_state:
    st.session_state.temperature = 0.7

chat_obj = load_chat(st.session_state.chat_id)
if chat_obj is None:
    chat_obj = new_chat()
    st.session_state.chat_id = chat_obj["id"]
ensure_chat_mode_fields(chat_obj)

# -------------------------
# Sidebar
# -------------------------
with st.sidebar:
    st.markdown("## 💬 Chats")

    if st.button("➕ New chat", use_container_width=True):
        c = new_chat()
        st.session_state.chat_id = c["id"]
        st.rerun()

    chats = list_chats()
    # chat selector
    chat_labels = [f"{c['title']}  ·  {c['id']}" for c in chats]
    chat_ids = [c["id"] for c in chats]
    if chat_ids:
        try:
            idx = chat_ids.index(st.session_state.chat_id)
        except ValueError:
            idx = 0
        chosen = st.selectbox("Open a chat", options=chat_ids, index=idx, format_func=lambda cid: next((x["title"] for x in chats if x["id"] == cid), cid))
        if chosen != st.session_state.chat_id:
            st.session_state.chat_id = chosen
            st.rerun()

    st.divider()
    st.markdown("## ⚙️ Settings")
    model_options = ["deepseek-chat", QWEN_IMAGE_MODEL]
    current_mode = chat_obj.get("chat_mode", "deepseek")
    default_model = QWEN_IMAGE_MODEL if current_mode == "qwen" else st.session_state.model
    if default_model not in model_options:
        default_model = "deepseek-chat"
    selected_model = st.selectbox("Model", options=model_options, index=model_options.index(default_model))

    if selected_model == QWEN_IMAGE_MODEL:
        if chat_obj.get("chat_mode") != "qwen":
            chat_obj["chat_mode"] = "qwen"
            save_chat(chat_obj)
            st.rerun()
    else:
        st.session_state.model = selected_model
        if chat_obj.get("chat_mode") != "deepseek":
            chat_obj["chat_mode"] = "deepseek"
            save_chat(chat_obj)
            st.rerun()

    st.session_state.temperature = st.slider("Temperature", 0.0, 1.5, float(st.session_state.temperature), 0.1)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🧹 Clear messages", use_container_width=True):
            # Keep system message
            chat_obj["messages"] = [m for m in chat_obj["messages"] if m["role"] == "system"]
            chat_obj["title"] = "New chat"
            save_chat(chat_obj)
            st.rerun()
    with col2:
        if st.button("🗑️ Delete chat", use_container_width=True):
            p = chat_path(st.session_state.chat_id)
            if p.exists():
                p.unlink()
            # open another chat or create new
            remaining = list_chats()
            if remaining:
                st.session_state.chat_id = remaining[0]["id"]
            else:
                st.session_state.chat_id = new_chat()["id"]
            st.rerun()

    st.divider()
    st.markdown("## 📦 Export")
    export_json = json.dumps(chat_obj, ensure_ascii=False, indent=2)
    st.download_button(
        "Download current chat (JSON)",
        data=export_json.encode("utf-8"),
        file_name=f"chat_{chat_obj['id']}.json",
        mime="application/json",
        use_container_width=True,
    )

# -------------------------
# Main header
# -------------------------
st.markdown(
    f"""
    <div style="display:flex;align-items:center;justify-content:space-between;">
      <div>
        <h2 style="margin-bottom:0;">{chat_obj.get("title","New chat")}</h2>
        <div style="opacity:0.7;font-size:0.9rem;">Chat ID: {chat_obj["id"]} · Updated: {chat_obj.get("updated_at","")}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# -------------------------
# Render messages (ChatGPT-like)
# -------------------------
def render_role(role: str):
    return "assistant" if role == "assistant" else "user"

for m in chat_obj["messages"]:
    if m["role"] == "system":
        continue  # hide system message
    with st.chat_message(render_role(m["role"])):
        render_message_content(m["content"])

# -------------------------
# Chat input at bottom
# -------------------------
chat_input_value = st.chat_input(
    "Message... (supports image upload)",
    accept_file=True,
    file_type=list(ALLOWED_IMAGE_EXTENSIONS),
)

def build_openai_input(messages):
    """Convert stored messages into Chat Completions format."""
    def to_model_content(content):
        if isinstance(content, str):
            return content
        if isinstance(content, dict):
            text = str(content.get("text", "")).strip()
            image_summary = str(content.get("image_summary", "")).strip()
            names = [img.get("name", "image") for img in content.get("images", [])]
            names_hint = f"[Uploaded image(s): {', '.join(names)}]" if names else ""
            return "\n\n".join(part for part in [text, image_summary, names_hint] if part.strip())
        return str(content)

    return [
        {"role": m["role"], "content": to_model_content(m["content"])}
        for m in messages
        if m["role"] in ("system", "user", "assistant")
    ]

if chat_input_value:
    if isinstance(chat_input_value, str):
        user_text = chat_input_value
        uploaded_files = []
    else:
        user_text = chat_input_value.text
        uploaded_files = list(chat_input_value.files or [])

    if not user_text.strip() and not uploaded_files:
        st.stop()

    invalid_files = [f.name for f in uploaded_files if not validate_image_file(f)]
    if invalid_files:
        st.error(
            "Unsupported image format. Allowed formats: "
            + ", ".join(ALLOWED_IMAGE_EXTENSIONS)
            + f". Invalid: {', '.join(invalid_files)}"
        )
        st.stop()

    if uploaded_files and (not qwen_api_key or not qwen_client):
        st.error("Missing Qwen API key. Set `QWEN_API_KEY` (or `DASHSCOPE_API_KEY`) in /Users/yipeng/Documents/coding/.env")
        st.stop()

    user_content = build_user_content(user_text, uploaded_files)
    route_mode = chat_obj.get("chat_mode", "deepseek")

    # Rule: once image appears, auto-switch this chat to Qwen mode.
    if uploaded_files:
        chat_obj["has_image_context"] = True
        if route_mode != "qwen":
            route_mode = "qwen"
            chat_obj["chat_mode"] = "qwen"
            st.info("Image detected: this chat switched to Qwen mode by default. You can manually switch back to DeepSeek.")

    # 1) append user message
    chat_obj["messages"].append({"role": "user", "content": user_content})
    autoset_title(chat_obj)

    # 2) show user message immediately
    with st.chat_message("user"):
        render_message_content(user_content)

    # 3) Route to selected model provider.
    if route_mode == "qwen":
        with st.chat_message("assistant"):
            try:
                if not qwen_api_key or not qwen_client:
                    raise RuntimeError("Missing Qwen API key.")
                if uploaded_files:
                    with st.spinner("Analyzing image with Qwen..."):
                        qwen_text = generate_image_summary_with_qwen(
                            user_content["images"],
                            user_text=user_text,
                        )
                else:
                    with st.spinner("Generating answer with Qwen..."):
                        qwen_text = generate_text_reply_with_qwen(chat_obj["messages"])
                acc = {
                    "text": qwen_text or "(No text output returned.)",
                    "source": QWEN_IMAGE_MODEL,
                }
                render_message_content(acc)
            except Exception as e:
                acc = {"text": f"⚠️ Qwen error: {e}", "source": QWEN_IMAGE_MODEL}
                render_message_content(acc)
    else:
        if not deepseek_api_key:
            st.error("Missing API key. Set `DEEPSEEK_API_KEY` (or `OPENAI_API_KEY`) in your environment/.env.")
            st.stop()

        # 3) text-only path: call DeepSeek and stream response
        with st.chat_message("assistant"):
            placeholder = st.empty()
            acc = ""

            try:
                stream = deepseek_client.chat.completions.create(
                    model=st.session_state.model,
                    messages=build_openai_input(chat_obj["messages"]),
                    temperature=st.session_state.temperature,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        acc += delta
                        placeholder.markdown(acc)
                if not acc:
                    acc = "(No text output returned.)"
                    placeholder.markdown(acc)

            except Exception as e:
                acc = f"⚠️ Error: {e}"
                placeholder.markdown(acc)

    # 4) save assistant message
    chat_obj["messages"].append({"role": "assistant", "content": acc})
    save_chat(chat_obj)

    # 5) rerun to ensure sidebar list updates ordering/timestamps
    st.rerun()
