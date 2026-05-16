from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt.tool_node import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool
from langchain_community.vectorstores.faiss import FAISS
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import TypedDict, Annotated
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage, SystemMessage
from dotenv import load_dotenv

import os

load_dotenv()  # Load environment variables from .env file

os.environ["LANGSMITH_PROJECT"] = "agentic_rag"

FILE_NAME = "data/Introduction-to-Agents.pdf"

model = ChatOllama(model="gpt-oss:120b-cloud")
embedding = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

# load the document
loader = PyPDFLoader(FILE_NAME)
docs = loader.load_and_split(RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200))

# create vector store
vector_store = FAISS.from_documents(docs, embedding)

# create retriever
retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 5, "lambda_mult": 0.5})

config = { "configurable": { "thread_id": "default_thread" } }

##################### Tools ######################
@tool()
def retrieve_documents(query: str) -> str:
    """ Retrieve relevant documents for a given query """
    # Placeholder implementation
    results = retriever.invoke(query)

    content = "\n\n".join([doc.page_content for doc in results])
    metadata = "\n".join([str(doc.metadata) for doc in results])

    return {"content": content, "metadata": metadata}

##################### nodes ######################
def chat_node(state: AgenticRAGState):
    system_message = SystemMessage(
        content="You are a helpful assistant. For questions about the uploaded PDF"
    )

    messages = [system_message, *state['messages']]

    ai_message = model_with_tools.invoke(messages, config=config)

    return { "messages": [ai_message] }

##################### main ######################

# Initialize the graph state
class AgenticRAGState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Initialize the checkpointer
checkpointer = InMemorySaver()

tools = [retrieve_documents]
tool_node = ToolNode(tools=tools)

# Initialize model with tools
model_with_tools = model.bind_tools(tools)

# Initialuze the graph
graph = StateGraph(AgenticRAGState)

# add nodes and edges
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

while True:
    query = input("Enter your query: ")
    if( query.lower() in ["exit", "quit"]):
        print("Goodbye!")
        break
    
    result = chatbot.invoke({ "messages": [HumanMessage(content=query)] }, config=config)
    print("AI:", result["messages"][-1].content)