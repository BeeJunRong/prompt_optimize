import streamlit as st

if "q" not in st.session_state:
    st.session_state.q = ""

def send():
    st.session_state.chat_val = st.session_state.q
    st.session_state.q = ""

st.text_area("Question", key="q")
st.button("Send", on_click=send)

if "chat_val" in st.session_state:
    st.write("Sent:", st.session_state.chat_val)
