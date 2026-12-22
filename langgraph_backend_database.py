from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict,Annotated
from pydantic import BaseModel, Field
import operator
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3


# load the llm trough you key
load_dotenv()

# make llm model
llm = ChatGroq(model = "qwen/qwen3.8-27b", temperature = 0.7, max_tokens=500)

# create State
class ChatState(TypedDict):
    messages:Annotated[list[BaseMessage], add_messages]


def chat_node(state:ChatState):

    # take user query from state
    messages = state['messages']

    # send to llm
    response = llm.invoke(messages)

    # response store state
    return {'messages':[response]}


conn = sqlite3.connect(database = 'chatbot.db', check_same_thread=False)
# Checkpoiter
checkpointer = SqliteSaver(conn = conn)

# Define graph 
graph = StateGraph(ChatState)

# add node
graph.add_node('chat_node',chat_node)

# add edges
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

# compile the graph
chatbot = graph.compile(checkpointer=checkpointer)


def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)



