import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import bs4

@st.cache_resource
def load_vector_store():
    st.info("Performing one-time setup: Loading documents, creating embeddings, and building the vector store. This may take a minute...")
    loader = WebBaseLoader(
        web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs=dict(parse_only=bs4.SoupStrainer(class_=("post-title", "post-content", "post-header")))
    )
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    vectorstore = Chroma.from_documents(documents=splits, embedding=OllamaEmbeddings(model="llama2"))
    st.success("One-time setup complete!")
    return vectorstore

st.title("🤖 Chat with a Web Page")
st.write("This chatbot uses Lilian Weng's blog post on LLM Agents as its knowledge base.")

vector_store = load_vector_store()
llm = Ollama(model="llama2")
prompt = ChatPromptTemplate.from_template(
    """Answer the following question based only on the provided context. 
    If you don't know the answer, just say that you don't know. Don't make up an answer.
    Context: {context}
    Question: {question}"""
)
chain = prompt | llm | StrOutputParser()
input_text = st.text_input("Ask a question about LLM agents based on the article:")

if input_text:
    st.write("Finding relevant information in the article...")
    retriever = vector_store.as_retriever()
    retrieved_docs = retriever.invoke(input_text)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    st.write("Generating the answer...")
    response = chain.invoke({"context": context, "question": input_text})
    st.write("### Answer")
    st.write(response)