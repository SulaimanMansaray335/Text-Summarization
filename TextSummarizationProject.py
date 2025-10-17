import os 
import streamlit as st
from dotenv import load_dotenv, find_dotenv
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import CharacterTextSplitter
from langchain.chains import load_summarize_chain
from langchain_core.documents import Document 
_ = load_dotenv(find_dotenv())
openai_api_key = os.environ["OPENAI_API_KEY"] 



def generate_response(txt):
    llm = OpenAI(temperature = 0, openai_api_key=openai_api_key)
    text_splitter = CharacterTextSplitter()
    texts = text_splitter.split_text(txt)
    docs = [Document(page_content=t) for t in texts]
    chain = load_summarize_chain(llm, chain_type = "map_reduce")
    return chain.run(docs) 



st.set_page_config(
    page_title = "Writing Text Summarization")

st.title("Writing Text Summarization")

txt_input = st.text_area(
    "Enter your Text",
    "",
    height = 200)

result = [] 
with st.form("summarize_form", clear_on_submit = True):
    openai_api_key = st.text_input(
    "OpenAI API Key",
    type = "password",
    disabled = not txt_input
    )
    submitted = st.form_submit_button("Submit")
    if submitted and openai_api_key.startswith("sk-"):
        response = generate_response(txt_input)
        result.append(response)
        del openai_api_key 
        
if len(result):
    st.info(response)