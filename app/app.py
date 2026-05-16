import streamlit as st
from main import run

st.title("Leukemia Detection System")

uploaded = st.file_uploader("Upload Blood Smear Image")

if uploaded:
    with open("temp.jpg","wb") as f:
        f.write(uploaded.read())

    st.write("Processing...")
    run("temp.jpg")
