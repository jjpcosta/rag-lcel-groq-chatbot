import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


load_dotenv()

def processar_documentos():
    print("--- Iniciando Ingestão de Dados ---")

    caminho_pdf = "data/documento.pdf"

    if not os.path.exists(caminho_pdf):
        print(f"ERRO: O arquivo {caminho_pdf} não foi encontrado.")
        return

    print(f"Lendo arquivo: {caminho_pdf}...")
    loader = PyPDFLoader(caminho_pdf)
    documentos = loader.load()

    print("Fragmentando texto (Chunking)...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,    
        chunk_overlap=200   
    )
    chunks = text_splitter.split_documents(documentos)
    print(f"Total de fragmentos criados: {len(chunks)}")

    print("Gerando Embeddings e salvando no FAISS (pode demorar um pouco)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vector_store = FAISS.from_documents(chunks, embeddings)

    vector_store.save_local("faiss_index")
    print("--- Ingestão Concluída com Sucesso! Índice salvo em 'faiss_index' ---")

if __name__ == "__main__":
    processar_documentos()
