# --- 1. IMPORTS ---
import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from huggingface_hub import login

# --- 2. ENVIRONMENT SETUP ---
load_dotenv()

# Hugging Face login
try:
    hf_token = os.getenv("HUGGINGFACE_TOKEN")
    if hf_token:
        login(token=hf_token)
    else:
        st.error("Hugging Face token not found in .env file")
        st.stop()
except Exception as e:
    st.error(f"Error logging in to Hugging Face: {e}")
    st.stop()

# --- 3. CORE FUNCTIONS ---

def get_pdf_text(pdf_docs):
    """Extracts text from PDF files."""
    text = ""
    for pdf in pdf_docs:
        try:
            pdf_reader = PdfReader(pdf)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
        except Exception as e:
            st.warning(f"Could not read one of the PDFs: {e}")
    return text

def get_text_chunks(text):
    """Splits text into manageable chunks."""
    if not text.strip():
        return []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    return text_splitter.split_text(text)

def get_vector_store(text_chunks):
    """Creates vector embeddings from text."""
    if not text_chunks:
        return None
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    return FAISS.from_texts(texts=text_chunks, embedding=embeddings)

def get_llm_answer(question, context_chunks):
    """Generates answers using a smaller LLM (under 3B parameters)."""
    if not context_chunks:
        return "No relevant context found to answer the question."
    
    # Using Microsoft's Phi-2 (2.7B parameters) - excellent for its size
    model_name = "microsoft/phi-2"
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True
        )
        
        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            truncation=True
        )
    except Exception as e:
        return f"Error loading model: {str(e)}"

    context_text = "\n\n".join([f"Source {i+1}: {chunk}" for i, chunk in enumerate(context_chunks[:3])])
    
    prompt_template = f"""Instruct: Answer the question using ONLY the context below. 
If the answer isn't in the context, say "I don't know."

Context:
{context_text}

Question: {question}

Answer:"""
    
    try:
        response = generator(
            prompt_template,
            return_full_text=False
        )[0]['generated_text']
        return response.strip()
    except Exception as e:
        return f"Error generating answer: {str(e)}"

# --- 4. STREAMLIT UI ---
def main():
    st.set_page_config(page_title="StudyMate Lite - Chat with PDFs", layout="wide")
    
    # Custom CSS
    st.markdown("""
    <style>
    .stApp { background-color: #F0F2F6; }
    .st-emotion-cache-z5f6ec {
        background: white;
        border-radius: 0.5rem;
        padding: 2rem;
        box-shadow: 0 4px 8px rgba(0,0,0,0.05);
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

    # Session state
    if "conversation" not in st.session_state:
        st.session_state.conversation = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

    # Header
    st.header("📚 StudyMate Lite: Efficient PDF Assistant")
    st.caption("Using Microsoft Phi-2 (2.7B parameter model) for fast, accurate responses")
    
    # Sidebar
    with st.sidebar:
        st.subheader("Your Documents")
        pdf_docs = st.file_uploader(
            "Upload PDFs and click Process",
            accept_multiple_files=True,
            type="pdf"
        )
        if st.button("Process Documents"):
            with st.spinner("Processing documents..."):
                try:
                    raw_text = get_pdf_text(pdf_docs)
                    if not raw_text:
                        st.error("No text could be extracted from the PDFs")
                        return
                    
                    text_chunks = get_text_chunks(raw_text)
                    if not text_chunks:
                        st.error("No valid text chunks were created")
                        return
                    
                    st.session_state.vector_store = get_vector_store(text_chunks)
                    if st.session_state.vector_store:
                        st.success("Documents processed successfully! You can now ask questions.")
                    else:
                        st.error("Failed to create vector store")
                except Exception as e:
                    st.error(f"Error processing documents: {str(e)}")

    # Chat interface
    for i, msg in enumerate(st.session_state.conversation):
        st.chat_message("user" if i % 2 == 0 else "assistant").write(msg)

    if user_question := st.chat_input("Ask about your documents"):
        if not st.session_state.vector_store:
            st.warning("Please upload and process documents first")
        else:
            st.session_state.conversation.append(user_question)
            st.chat_message("user").write(user_question)
            
            with st.spinner("Analyzing your question..."):
                try:
                    docs = st.session_state.vector_store.similarity_search(user_question, k=3)
                    answer = get_llm_answer(user_question, [d.page_content for d in docs])
                    st.session_state.conversation.append(answer)
                    st.chat_message("assistant").write(answer)
                    
                    with st.expander("View reference sources"):
                        for i, doc in enumerate(docs):
                            st.write(f"**Source {i+1}:**")
                            st.info(doc.page_content)
                except Exception as e:
                    st.error(f"Error processing your question: {str(e)}")

if __name__ == "__main__":
    main()