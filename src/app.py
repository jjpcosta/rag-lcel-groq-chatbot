import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Configuração da Página
st.set_page_config(page_title="Chat RAG (v1.0 Native)", page_icon="⚡")
st.title("⚡ Chatbot RAG - LangChain v1.0 (LCEL Puro)")

load_dotenv()

# Função auxiliar para formatar os documentos recuperados
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

@st.cache_resource
def carregar_banco():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    try:
        return FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        st.error(f"Erro ao carregar banco: {e}")
        return None

# --- A Mágica do LCEL (Sem 'chains' prontas) ---
def configurar_rag_puro(vector_store):
    llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0)


    retriever = vector_store.as_retriever()

    # Prompt simples e direto
    template = """Responda à pergunta com base apenas no seguinte contexto:
    {context}

    Pergunta: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    # AQUI ESTÁ A DIFERENÇA: Construímos a corrente manualmente
    # 1. 'context': busca os docs e formata como string
    # 2. 'question': passa a pergunta do usuário adiante
    # 3. | prompt: joga tudo no template
    # 4. | llm: manda para a IA
    # 5. | StrOutputParser: converte a resposta em texto simples
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

# --- Interface ---
vector_store = carregar_banco()

if vector_store:
    rag_chain = configurar_rag_puro(vector_store)

    pergunta = st.text_input("Digite sua pergunta:")

    if pergunta:
        with st.spinner("Processando com LCEL..."):
            try:
                # No LCEL puro, invocamos passando apenas a string da pergunta
                resposta = rag_chain.invoke(pergunta)

                st.success("Resposta:")
                st.write(resposta)

            except Exception as e:
                st.error(f"Erro: {e}")
else:
    st.warning("Rode o ingestao.py primeiro!")
