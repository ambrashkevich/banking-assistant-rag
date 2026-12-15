import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Банковский FAQ-Ассистент", page_icon="🏦")
st.title("🏦 FAQ-Ассистент по банковским продуктам")
st.caption("RAG-система на базе PostgreSQL (pgvector) + Qwen2.5-1.5B-Instruct")

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Здравствуйте! Задайте вопрос по вкладам, банковским картам или кредитам.",
        }
    ]

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            conf = msg.get("confidence", 0.0)
            lat = msg.get("latency_ms", 0)
            st.caption(f"Уверенность поиска: {conf:.2%} | Время ответа: {lat} мс")
            with st.expander("📚 Источники ответа"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['doc_name']}** (сходство: `{src['similarity']:.2f}`)\n\n"
                        f"> {src['chunk_text']}"
                    )
        if msg.get("log_id") and not msg.get("rated"):
            col1, col2, _ = st.columns([1, 1, 8])
            with col1:
                if st.button("👍", key=f"up_{idx}"):
                    requests.post(
                        f"{API_URL}/api/v1/feedback",
                        json={"log_id": msg["log_id"], "is_positive": True},
                        timeout=5,
                    )
                    msg["rated"] = True
                    st.rerun()
            with col2:
                if st.button("👎", key=f"down_{idx}"):
                    requests.post(
                        f"{API_URL}/api/v1/feedback",
                        json={"log_id": msg["log_id"], "is_positive": False},
                        timeout=5,
                    )
                    msg["rated"] = True
                    st.rerun()

if prompt := st.chat_input("Введите ваш вопрос (например: минимальный срок вклада Накопительный)..."):
    clean_prompt = prompt.strip()
    if len(clean_prompt) < 3:
        st.warning("Введите содержательный вопрос (минимум 3 символа).")
    else:
        st.session_state.messages.append({"role": "user", "content": clean_prompt})
        with st.chat_message("user"):
            st.write(clean_prompt)

        try:
            response = requests.post(
                f"{API_URL}/api/v1/chat",
                json={"question": clean_prompt, "top_k": 3},
                timeout=60,
            )
            if response.status_code == 200:
                data = response.json()
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": data["answer"],
                        "sources": data.get("sources", []),
                        "confidence": data.get("confidence", 0.0),
                        "latency_ms": data.get("latency_ms", 0),
                        "log_id": data.get("log_id"),
                    }
                )
                st.rerun()
            else:
                st.error(f"Ошибка API ({response.status_code}): {response.text}")
        except Exception as exc:
            st.error(f"Не удалось подключиться к серверу API: {exc}")