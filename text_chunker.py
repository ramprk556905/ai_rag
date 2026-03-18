from langchain_text_splitters import RecursiveCharacterTextSplitter
from doc_loader import documents

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=75
)

chunks = splitter.split_documents(documents)