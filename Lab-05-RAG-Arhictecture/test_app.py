import streamlit as st

st.title("Streamlit Connection Test")

question = st.chat_input("Enter a message")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        st.write("Connection successful!")