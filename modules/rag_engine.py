import os
# --- SAFE IMPORTS (Do not change) ---
from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import LlamaCpp
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

class RAGEngine:
    def __init__(self, data_path, model_path):
        self.data_path = data_path
        self.model_path = model_path
        self.qa_chain = None
        
        print(" [RAG] Loading Llama-3 Model...")
        self.llm = LlamaCpp(
            model_path=self.model_path,
            temperature=0.1,  # Low temperature for factual accuracy
            max_tokens=1024,  # Allow longer answers
            n_ctx=2048,
            n_gpu_layers=0,   # 0 = CPU Only (Safe Mode)
            verbose=False
        )
        
        print(" [RAG] Loading Embeddings (Small Version)...")
        # We use the 'small' model (300MB) for speed
        self.embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-small")
        
        self.retriever = self._build_retriever()
        if self.retriever:
            self.qa_chain = self._build_chain()

    def _build_retriever(self):
        print(f" [RAG] Scanning '{self.data_path}'...")
        docs = []
        
        # Check if path is a file or folder
        if os.path.isfile(self.data_path):
            loader = PyPDFLoader(self.data_path)
            docs = loader.load()
        elif os.path.isdir(self.data_path):
            loader = PyPDFDirectoryLoader(self.data_path)
            docs = loader.load()
            
        if not docs:
            print(" [ERROR] No PDFs found! Please check your data folder.")
            return None
            
        print(f" [RAG] Processing {len(docs)} pages...")
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        
        # Build Search Engine
        vectorstore = FAISS.from_documents(chunks, self.embeddings)
        faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        
        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = 3
        
        return EnsembleRetriever(
            retrievers=[bm25_retriever, faiss_retriever], 
            weights=[0.4, 0.6]
        )

    def _build_chain(self):
        # The prompt forces the AI to answer in Bengali
        template = """
        You are an expert Agricultural Advisor.
        
        CONTEXT (English):
        {context}
        
        QUESTION (Bengali):
        {question}
        
        INSTRUCTION:
        Answer the question in BENGALI using only the Context above.
        If the answer is not in the context, say "I do not know" in Bengali.
        
        ANSWER (Bengali):
        """
        prompt = PromptTemplate(template=template, input_variables=["context", "question"])
        
        return RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            chain_type_kwargs={"prompt": prompt}
        )

    def query(self, question):
        if not self.qa_chain:
            return "Error: System not ready."
        return self.qa_chain.invoke({"query": question})['result']