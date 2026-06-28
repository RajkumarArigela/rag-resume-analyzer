from utils import extract_text_from_pdf
from ingest import create_vector_store

text = extract_text_from_pdf("data/sample.pdf")
create_vector_store(text)

print("Vector store created successfully!")