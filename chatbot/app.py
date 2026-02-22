from fastapi import FastAPI
from langchain.prompts import ChatPromptTemplate
from langserve import add_routes
import uvicorn
import os
from langchain_community.llms import Ollama
from dotenv import load_dotenv

load_dotenv()

os.environ['LANGCHAIN_API_KEY'] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"

app = FastAPI(
    title="Langchain Server",
    version="1.0",
    description="A simple API Server"  # Fixed typo: 'decsription' → 'description'
)

# Add base model route
add_routes(
    app,
    Ollama(model="llama2"),
    path="/llama"
)

# Create essay chain
llm = Ollama(model="llama2")
prompt_template = ChatPromptTemplate.from_template(
    "Write me an essay about {topic} with 500 words"
)
essay_chain = prompt_template | llm

add_routes(
    app,
    essay_chain,
    path="/essay"
)

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)