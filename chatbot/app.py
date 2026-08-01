from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate #initial prompt template
from langchain_core.output_parsers import StrOutputParser #default output parser
from langsmith import traceable

import streamlit as st 
import os
from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
##LANGSMITH TRACKING
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGCHAIN_PROJECT", "tutorial1"))

##Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries."),
        ("user", "Question: {question}"),
    ]
)

##streamlit framework

st.title('Langchain Demo with Ollama + Llama 3.1')
input_text=st.text_input("Search the topic you want")

#Ollama LLM
llm = ChatOllama(model="llama3.1", temperature=0.7, base_url="http://localhost:11434")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

@traceable(name="chatbot_query")
def run_chatbot(question: str) -> str:
    return chain.invoke({"question": question})

st.caption("Traces are being sent to LangSmith for this app.")

if input_text:
    try:
        st.write(run_chatbot(input_text))
    except Exception as exc:
        st.error("The chatbot could not respond right now.")
        st.caption(f"Details: {exc}")
