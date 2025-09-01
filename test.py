# arxiv -- research paper 

# tools creation
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun 
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper

# used the inbuild tool
api_wrapper_wiki = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=250)
wiki = WikipediaQueryRun(api_wrapper=api_wrapper_wiki)
# wiki.description

api_wrapper_arxiv = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=250)
arxiv = ArxivQueryRun(api_wrapper=api_wrapper_arxiv)
# arxiv.description

from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain.agents import create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate

import os 
from dotenv import load_dotenv
load_dotenv()

google_api_key = os.getenv('GEMINI_API_KEY')
groq_api_key = os.getenv('GEMINI_API_KEY')

loader = WebBaseLoader("https://docs.smith.langchain.com")
docs = loader.load()
documents = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",  # required
    google_api_key=google_api_key  # optional if set in env
)
vectordb = FAISS.from_documents(documents, embedding= embeddings)
retriever = vectordb.as_retriever()
# retriever

from langchain.tools.retriever import create_retriever_tool
retrieval_tool = create_retriever_tool(retriever, "langsmith-search", "Search any information about Langsmith")
# retrieval_tool

tools = [wiki, arxiv, retrieval_tool]

llm = ChatGroq(groq_api_key= groq_api_key, model_name ="openai/gpt-oss-20b")



prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI assistant that can use tools when needed."),
    ("user", "{input}"),
    ("assistant", "{agent_scratchpad}")
])



agent = create_tool_calling_agent(llm, tools, prompt)
# agent executer :
from langchain.agents import AgentExecutor
agent_executer = AgentExecutor(agent=agent, tools = tools, verbose= True)

agent_executer.invoke({"input":"Tell me about Langsmith"})