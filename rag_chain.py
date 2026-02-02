import os
from typing import TypedDict, Literal

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- 1. Setup Retrieval ---
# --- 1. Setup Retrieval ---
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_retriever():
    """Initializes and returns the InMemoryVectorStore retriever."""
    # Since we switched to in-memory, we must ingest data every time the app starts.
    file_path = "product_info.txt"
    print(f"DEBUG: Looking for file at {os.path.abspath(file_path)}")
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return None

    try:
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
        print(f"DEBUG: Loaded {len(docs)} docs")
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        print(f"DEBUG: Created {len(splits)} splits")
        
        embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
        # vectorstore = InMemoryVectorStore(embedding=embeddings) # Syntax varies slightly by version
        # Using from_documents is safer
        print("DEBUG: Creating vectorstore...")
        vectorstore = InMemoryVectorStore.from_documents(
            documents=splits,
            embedding=embeddings
        )
        print("DEBUG: Vectorstore created")
        return vectorstore.as_retriever()
    except Exception as e:
        print(f"Error initializing vector store: {e}")
        import traceback
        traceback.print_exc()
        return None


# --- 2. Setup LLM ---
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

# --- 3. Define Flow State ---
class GraphState(TypedDict):
    question: str
    classification: str
    response: str

# --- 4. Nodes ---

def classify_query(state: GraphState):
    """
    Classifies the user query into: 'product', 'return', or 'general'.
    """
    question = state["question"]
    
    system_prompt = """You are a customer support query classifier.
    Classify the user's query into exactly one of three categories:
    1. "product" - Questions about product features, specs, price, or availability.
    2. "return" - Questions about return policy, refunds, or exchanges.
    3. "general" - Greetings, pleasantries, or questions unrelated to specific products/policies.
    
    Output ONLY the category name in lowercase: product, return, or general.
    """
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])
    
    chain = prompt | llm | StrOutputParser()
    classification = chain.invoke({"question": question}).strip().lower()
    
    # Fallback/Safety in case of extra text
    if "product" in classification: classification = "product"
    elif "return" in classification: classification = "return"
    else: classification = "general"
    
    return {"classification": classification}

def handle_product_query(state: GraphState):
    """
    Handles product questions using RAG.
    """
    question = state["question"]
    retriever = get_retriever()
    
    if not retriever:
        return {"response": "System Error: Knowledge base not found."}

    # RAG Prompt
    template = """Answer the question based ONLY on the following context:
    {context}
    
    Question: {question}
    
    If the answer is not in the context, say "I apologize, but I cannot find that information in my database. Let me connect you with a real human support agent for further assistance."
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join([d.page_content for d in docs])
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    response = rag_chain.invoke(question)
    return {"response": response}

def handle_return_query(state: GraphState):
    """
    Handles return policy questions using RAG (or direct logic since it's simple).
    We'll use RAG to be consistent with the instructions to use the KB.
    """
    # Reuse the same RAG logic, as 'return policy' is in the text file.
    return handle_product_query(state)

def handle_general_escalation(state: GraphState):
    """
    Handles general queries or escalates if unknown.
    """
    question = state["question"]
    # Simple check for greetings vs actual issues
    greetings = ["hi", "hello", "hey", "good morning"]
    if any(g.lower() in question.lower() for g in greetings) and len(question.split()) < 5:
        return {"response": "Hello! How can I help you with TechGear products today?"}
    
    return {"response": "I apologize, but I am not sure about that. Let me connect you with a real human support agent for further assistance."}

# --- 5. Graph Construction ---

workflow = StateGraph(GraphState)

# Add Nodes
workflow.add_node("classifier", classify_query)
workflow.add_node("rag_responder", handle_product_query) # Handles both product & return via RAG
workflow.add_node("escalation", handle_general_escalation) 

# Set Entry Point
workflow.set_entry_point("classifier")

# Conditional Edges
def route_query(state: GraphState):
    cls = state["classification"]
    if cls == "product":
        return "rag_responder"
    elif cls == "return":
        return "rag_responder" # Task implies using RAG for answers, return policy is in KB
    else:
        return "escalation"

workflow.add_conditional_edges(
    "classifier",
    route_query,
    {
        "rag_responder": "rag_responder",
        "escalation": "escalation"
    }
)

# Edges to End
workflow.add_edge("rag_responder", END)
workflow.add_edge("escalation", END)

# Compile
app = workflow.compile()

if __name__ == "__main__":
    # Simple test
    print("Graph compiled. Running test query...")
    try:
        res = app.invoke({"question": "What is the price of SmartWatch Pro X?"})
        print(res)
    except Exception as e:
        print(f"Test failed (expected if API key missing): {e}")
