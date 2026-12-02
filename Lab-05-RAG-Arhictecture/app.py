import streamlit as st
from rag_pipeline import ask_question

st.set_page_config(
    page_title="University AI Assistant",
    page_icon="🎓"
)

st.title("🎓 University AI Assistant")

st.caption("Ask questions based on university documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Get user question
question = st.chat_input(
    "Ask your university question..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Generating answer..."):
            answer = ask_question(question)

        st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })