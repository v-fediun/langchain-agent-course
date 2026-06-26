from dotenv import load_dotenv
load_dotenv()

from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage

# from langchain_community.tools.tavily_search import TavilySearchResults
from tavily import TavilyClient
from langchain_tavily import TavilySearch

from langchain.agents import create_agent
from langchain_core.prompts import PromptTemplate
from langchain.chat_models import init_chat_model

from langsmith import traceable

tool = TavilySearch(max_results=2)
print(type(tool))
print(tool.name)

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]

# from langgraph.checkpoint.sqlite import SqliteSaver
# memory = SqliteSaver.from_conn_string(":memory:")

from langgraph.checkpoint.memory import InMemorySaver

memory = InMemorySaver()

class Agent:
    def __init__(self, model, tools, checkpointer, system=""):
        self.system = system
        graph = StateGraph(AgentState)
        graph.add_node("llm", self.call_ai)
        graph.add_node("action", self.take_action)
        graph.add_conditional_edges(
            "llm",
            self.exist_action,
            {True: "action", False: END}
        )
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")
        self.graph = graph.compile(
            checkpointer=checkpointer)
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def exist_action(self, state: AgentState):
        result = state["messages"][-1]
        return len(result.tool_calls) > 0

    def call_ai(self, state: AgentState):
        messages = state["messages"]
        if self.system:
            messages = [SystemMessage(content=self.system)] + messages
        message = self.model.invoke(messages)
        return {'messages': [message]}

    def take_action(self, state: AgentState):
        # print(state["messages"][-1])
        tool_calls = state["messages"][-1].tool_calls
        results = []

        for t in tool_calls:
            print(f"[Tool Call]: {t}")
            result = self.tools[t['name']].invoke(t['args'])
            results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
        print("Back to the model!")
        return {'messages': results}
    

prompt = """You are a smart research assistant. Use the search engine to look up information. \
You are allowed to make multiple calls (either together or in sequence). \
Only look up information when you are sure of what you want. \
If you need to look up some information before asking a follow up question, you are allowed to do that!
"""
model = ChatOllama(model="gpt-oss:20b", temperature=0.2)
abot = Agent(model=model, tools=[tool], checkpointer=memory, system=prompt)

# from IPython.display import Image
# Image(abot.graph.get_graph().draw_png())

# static
# messages = [HumanMessage(content="What is the weather in sf?")]
# result = abot.graph.invoke({"messages": messages})
# print(result["messages"][-1].content)

#streaming

messages = [HumanMessage(content="What is the weather in sf?")]
thread = {"configurable": {"thread_id": "1"}}
for event in abot.graph.stream({"messages": messages}, config=thread):
    for v in event.values():
        print(v)


messages = [HumanMessage(content="What about in la?")]
thread = {"configurable": {"thread_id": "1"}}
for event in abot.graph.stream({"messages": messages}, config=thread):
    for v in event.values():
        print(v)

messages = [HumanMessage(content="Which is warmer?")]
thread = {"configurable": {"thread_id": "2"}}
for event in abot.graph.stream({"messages": messages}, config=thread):
    for v in event.values():
        print(v)
