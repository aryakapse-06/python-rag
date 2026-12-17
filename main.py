import os 
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)

#LOAD ENVIRONMENT VARIABLES

load_dotenv();

api_key =  os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found in .env file");

#LOAD PDF DOCUMENT

pdf_path = "documents/python.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF not found: {pdf_path}")

loader = PyPDFLoader(pdf_path)

documents = loader.load()

print("PDF loaded successfully!")

#SPLIT DOCUMENT INTO CHUNKS

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50
)
chunks = text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))

#CREATE EMBEDDINGS

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("Embeddings created successfully!")

#STORE VECTORS IN FAISS

vectorstore = FAISS.from_documents(
     chunks,
    embeddings

)
print("Vectors stored in FAISS successfully!")

#CREATE RETRIEVER
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

#CONNECT GROQ LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=api_key
)

#CREATE PROMPT TEMPLATE
prompt = ChatPromptTemplate.from_template(
    """
    Answer the question using only the given context.

    If the answer is not available in the context,
    say: I don't know based on the provided document.

    Context:
    {context}

    Question:
    {input}

    Answer:
    """
)

#CREATE DOCUMENT CHAIN

question_answer_chain = create_stuff_documents_chain(
    llm,
    prompt
)

# CREATE RAG CHAIN

rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)

#ASK QUESTIONS
print("\n================================")
print("       PDF AI CHATBOT")
print("================================")

print("Ask questions about your PDF.")
print("Type 'exit' to stop the chatbot.")


while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Chatbot stopped. Goodbye!")
        break

    if not question.strip():
        print("Please enter a question.")
        continue

    try:

        response = rag_chain.invoke({
            "input": question
        })

        print("\nAI Answer:")
        print(response["answer"])

        print("\nSource Pages:")

        pages = set()

        for doc in response["context"]:
            page = doc.metadata.get("page")

            if page is not None:
                pages.add(page + 1)

        print(sorted(pages))

    except Exception as e:
        print("Error:", e)
