# from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import langchain_core.prompts
import langchain_core.output_parsers
import langchain_community.llms
import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Set Langchain environment variables (optional for tracing)
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"

# Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries."),
        ("user", "Question: {question}")
    ]
)

# Streamlit UI
st.title("Langchain Demo with LLaMA2 (Ollama)")
input_text = st.text_input("Search the topic you want")

# Initialize LLaMA2 LLM via Ollama
llm = Ollama(model="llama2")
output_parser = StrOutputParser()

# Combine prompt → LLM → parser
chain = prompt | llm | output_parser

# Handle user input
if input_text:
    response = chain.invoke({"question": input_text})
    st.write(response)
