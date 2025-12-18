import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()
from ingest import ingest_pdf
from retriever import retrieve_docs
from prompt import build_prompt
from llm import generate_answer

st.set_page_config(page_title="RAG System", layout="wide")
st.title("📄 RAG System (Streamlit Only)")

# ---------- PDF Upload ----------
st.header("1️⃣ Upload & Ingest Document")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    pdf_path = f"data/uploaded_pdfs/{uploaded_file.name}"
    os.makedirs("data/uploaded_pdfs", exist_ok=True)

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.button("Ingest PDF"):
        msg = ingest_pdf(pdf_path)
        st.success(msg)

# ---------- Query ----------
st.header("2️⃣ Ask Question")

query = st.text_input("Enter your question")

if query:
    docs = retrieve_docs(query)

    context = "\n\n".join([d.page_content for d in docs])
    prompt = build_prompt(context, query)
    answer = generate_answer(prompt)

    st.subheader("Answer")
    st.write(answer)
