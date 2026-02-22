
from langchain_community.document_loaders import TextLoader

# loader = TextLoader("C:/Program Files (x86)/WinHTTrack/history.txt")
# print(loader.load())

import os 
import bs4
from dotenv import load_dotenv
load_dotenv()
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")

#web based loader


from langchain_community.document_loaders import WebBaseLoader

loader=WebBaseLoader(web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
                     bs_kwargs=dict(parse_only=bs4.SoupStrainer(
                         class_=("post-title","post-content","post-header")

                     )))

textdoucment = loader.load()
print(textdoucment)


from langchain.text_splitter import RecursiveCharacterTextSplitter
text_spliter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
document=text_spliter.split_documents(textdoucment)

from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

embeddings = OllamaEmbeddings()
db = Chroma.from_documents(document,OllamaEmbeddings())

query = "What is chain of thought"
retrived_result = db.similarity_search(query)

print(retrived_result[:5].page_content)

from langchain_community.vectorstores import faiss
db = faiss.from_documents(document[:15],OllamaEmbeddings())