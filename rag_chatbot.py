import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA

# ===================== CONFIG =====================
API_KEY = os.getenv("GCP_API_KEY")
os.environ["GOOGLE_API_KEY"] = API_KEY   # Make sure this is correct

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",      # ✅ Updated working model
    temperature=0.7
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
# ================================================

print("📄 Loading documents from 'data/' folder...")

loader = PyPDFDirectoryLoader("data/")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
texts = text_splitter.split_documents(documents)

print(f"✅ Loaded {len(texts)} text chunks")

vectorstore = Chroma.from_documents(
    documents=texts,
    embedding=embeddings,
    persist_directory="chroma_db"
)

print("✅ Vector database ready!")

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

print("🤖 Chatbot is ready! Type 'exit' to quit.\n")

while True:
    question = input("You: ")
    if question.lower() in ["exit", "quit", "bye"]:
        print("👋 Goodbye!")
        break
    
    response = qa_chain.invoke({"query": question})
    print(f"\nBot: {response['result']}\n")