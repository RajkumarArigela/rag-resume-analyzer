import os

import streamlit as st

from ingest import create_vector_store
from rag_pipeline import get_rag_response
from utils import extract_text_from_pdf


def main():
    st.title("AI Resume-JD Analyzer")

    uploaded_file = st.file_uploader("Upload Resume or JD", type="pdf")

    if uploaded_file:
        os.makedirs("data", exist_ok=True)
        file_path = os.path.join("data", uploaded_file.name)

        with open(file_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        text = extract_text_from_pdf(file_path)
        if not text.strip():
            st.error("No text could be extracted from this PDF.")
        else:
            create_vector_store(text)
            st.success("Document processed successfully!")

    query = st.text_input("Ask a question")

    if query:
        try:
            response = get_rag_response(query)
            st.write(response)
        except FileNotFoundError:
            st.error("Upload and process a PDF before asking a question.")
        except ValueError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Something went wrong: {error}")


if __name__ == "__main__":
    main()
