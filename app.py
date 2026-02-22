from fastapi import FastAPI
from langchain.prompts import ChatPromptTemplate
from langserve import add_routes
import uvicorn
import os
from langchain_community.llms import Ollama
from dotenv import load_dotenv

load_dotenv()

os.environ['LANGCHAIN_API_KEY']=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"

app=FastAPI(
    title="Langchain Server",
    version="1.0",
    description="A simple API Server"

)

add_routes(
    app,
    Ollama(),
    path="/llama"
)
##ollama llama2
llm=Ollama(model="llama2")

prompt2=ChatPromptTemplate.from_template("Write me an essay about {topic} with 500 words")

add_routes(
    app,
    prompt2|llm,
    path="/essay"


)

if __name__=="__main__":
    uvicorn.run(app,host="localhost",port=8000)
