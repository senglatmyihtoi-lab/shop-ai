from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

def get_delivery_cost(items: int) -> str:
    """Get the total price for a number of deliveries."""
    return f"The total delivery cost for {items} deliveries is {items * 3000} kyats."

llm = ChatOllama(model="llama3.2:3b")
llm_with_tools = llm.bind_tools([get_delivery_cost])

def agent(state: MessagesState):
    question = state["messages"][-1].content.lower()
    model = llm_with_tools if "deliver" in question else llm
    return {"messages": [model.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode([get_delivery_cost]))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", END)
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "user-1"}}

while True:
    question = input("You: ")
    if question == "exit":
        break
    result = graph.invoke({"messages": [("user", question)]}, config)
    print("AI:", result["messages"][-1].content)
