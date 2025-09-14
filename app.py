import streamlit as st
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain.agents import initialize_agent, AgentType, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate
from langchain.callbacks import StreamlitCallbackHandler

import os 
from dotenv import load_dotenv
load_dotenv()

google_api_key = os.getenv('GEMINI_API_KEY')
groq_api_key = os.getenv('GROQ_API_KEY')

# used the inbuild tool
api_wrapper_wiki = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=250)
wiki = WikipediaQueryRun(api_wrapper=api_wrapper_wiki)

api_wrapper_arxiv = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=250)
arxiv = ArxivQueryRun(api_wrapper=api_wrapper_arxiv)

search = DuckDuckGoSearchRun(name ="Search")

st.title("Chat And Search Now !!")
"""
We are using 'Streamlit callback handler' to display the thoughts and actions of the agent in an interactive streamlit app.
"""
# st.secrets["GROQ_API_KEY"]
if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role": "assistant","content":"Hi, I'm a chatbot who can search the web. How can I help you?" }
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt:=st.chat_input(placeholder="What is Machine learning ?"):
    st.session_state.messages.append({"role":"user", "content":prompt})
    st.chat_message("user").write(prompt)

    llm = ChatGroq(groq_api_key= groq_api_key, model_name ="gemma2-9b-it", streaming = True)
    tools =[search, arxiv, wiki]

    search_agent = initialize_agent(tools, llm, agent= AgentType.ZERO_SHOT_REACT_DESCRIPTION, handle_parsing_errors= True)

    with st.chat_message("assistant"):
        st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts =True)
        response = search_agent.run(st.session_state.messages, callbacks =[st_cb])
        st.session_state.messages.append({'role':'assistant', 'content': response})
        st.write(response)



