# 🤖 Chatbot Corporativo RAG (GenAI)

Projeto de Engenharia de Dados focado em Generative AI, utilizando a técnica RAG (Retrieval-Augmented Generation) para consulta de documentos PDF privados.

## 🛠️ Tecnologias Utilizadas
- **Linguagem:** Python 3.11
- **Orquestração:** LangChain (v1.0+ / LCEL Nativo)
- **LLM:** Llama 3.3 (via Groq API)
- **Banco Vetorial:** FAISS (Facebook AI Similarity Search)
- **Embeddings:** HuggingFace (all-MiniLM-L6-v2)
- **Interface:** Streamlit

## 🚀 Como Rodar
1. Clone o repositório.
2. Crie um ambiente virtual: `python -m venv venv`
3. Instale as dependências: `pip install -r requirements.txt`
4. Crie um arquivo `.env` com sua `GROQ_API_KEY`.
5. Coloque seu PDF na pasta `data/`.
6. Execute a ingestão: `python src/ingestao.py`
7. Inicie o chat: `streamlit run src/app.py`

## 🧠 Destaques Técnicos
- Implementação moderna usando **LCEL (LangChain Expression Language)**.
- Pipeline de ingestão desacoplado da interface.
- Tratamento de erros e verificação de compatibilidade de modelos.
