## RAG Q&A Conversation With PDF Including Chat History
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import trim_messages

load_dotenv()

## Langsmith Tracking
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="RAG Q&A App with multiple PDFs upload & Chat History"

os.environ['HF_TOKEN']=os.getenv("HF_TOKEN")
embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


## set up Streamlit 
st.title("Conversational RAG With PDF uplaods and chat history")
st.write("Upload Pdf's and chat with their content")

## Input the Groq API Key
api_key=st.text_input("Enter your Groq API key:",type="password")

## Check if groq api key is provided
if api_key:
    llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=api_key
    )

    ## chat interface
    session_id=st.text_input("Session ID",value="default_session")
    
    ## statefully manage chat history

    if 'store' not in st.session_state:
        st.session_state.store={}

    uploaded_files = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)
    ## Process uploaded  PDF's
    if uploaded_files:
        all_documents=[]
        for file in uploaded_files:
            pdf_path = os.path.join("uploads", file.name)
            os.makedirs("uploads", exist_ok=True)
            with open(pdf_path, "wb") as f:
                f.write(file.getvalue())
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            all_documents.extend(docs)

        # Split and create embeddings for the documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
        splits = text_splitter.split_documents(all_documents)
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        retriever = vectorstore.as_retriever()

        ## Prompt Template
        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context and the chart history to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise."
            "\n\n"
            "{context}"
            )
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}")
            ]
            )
        
        rag_chain = (
            {
                "context": RunnableLambda(lambda x: retriever.invoke(x["input"])),
                "input": RunnablePassthrough(),
                "chat_history": RunnableLambda(lambda x: x.get("chat_history", []))
                }
                | prompt
                | llm
                | StrOutputParser()
                )
        
        trimmer = trim_messages(
            max_tokens=500,        # max tokens for the trimmed history
            strategy="last",      # keep the last messages
            token_counter=llm,    # LLM instance used to estimate tokens
            include_system=True,  # include system messages in trimming
            allow_partial=False,  # don't include partial messages
            start_on="human"      # trimming starts from human messages
            )

        def get_session_history(session_id:str)->BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id]=ChatMessageHistory()
            return st.session_state.store[session_id]
        
        # Create a wrapper to get trimmed history
        def get_trimmed_history(session_id: str):
            history = get_session_history(session_id)
            return trimmer.invoke(history.messages)
        
        conversational_rag_chain=RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            preprocess_history=lambda session_id, 
            _: get_trimmed_history(session_id)
        )

        user_input = st.text_input("Your question:")
        if user_input:
            session_history=get_session_history(session_id)
            trimmed_history=get_trimmed_history(session_id)
            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={
                    "configurable": {"session_id":session_id}
                },  # constructs a key "abc123" in `store`.
            )
            st.write("Store: ",st.session_state.store)
            st.write("Assistant: ", response)
            st.write("Chat History: ", session_history.messages)
            st.write("Trimmed History: ", trimmed_history)
else:
    st.warning("Please enter the Groq API Key")