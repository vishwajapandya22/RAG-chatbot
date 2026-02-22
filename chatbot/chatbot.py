import os
import bs4
from dotenv import load_dotenv

from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")

print("--- 1. Loading document from the web... ---")
loader=WebBaseLoader(web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
                     bs_kwargs=dict(parse_only=bs4.SoupStrainer(
                         class_=("post-title","post-content","post-header")
                     )))
text_document = loader.load()
print("--- Document loaded successfully. ---")

print("\n--- 2. Splitting document into chunks... ---")
text_spliter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
documents = text_spliter.split_documents(text_document)
print(f"--- Document split into {len(documents)} chunks. ---")

print("\n--- 3. Initializing embeddings model and creating ChromaDB. ---")
print(">>> THIS NEXT STEP CAN TAKE SEVERAL MINUTES. PLEASE BE PATIENT. <<<")
embeddings = OllamaEmbeddings(model="llama2")
db = Chroma.from_documents(documents=documents, embedding=embeddings)
print("--- ChromaDB created and documents embedded successfully. ---")

query = "What is chain of thought"
print(f"\n--- 4. Performing similarity search for query: '{query}'... ---")
retrieved_results = db.similarity_search(query)
print("--- Search complete. ---")

print("\n\n\n--- MOST RELEVANT DOCUMENT CHUNK FOUND ---")
print(retrieved_results[0].page_content)
print("\n--- END OF SCRIPT ---")