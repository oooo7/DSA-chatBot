from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
 
load_dotenv()
 
def ingest():
    print("Loading DSA knowledge base...")
    loader = TextLoader("knowledge_base/dsa_knowledge.txt", encoding="utf-8")
    documents = loader.load()
 
    print("Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n===", "\n\n", "\n", " "]
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")
 
    print("Creating embeddings (this may take 1-2 mins first time)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local("vectorstore")
    print("Done! Vector store saved to ./vectorstore")
 
if __name__ == "__main__":
    ingest()
