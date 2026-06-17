print("AGENT STARTED")

from typing import List
from pydantic import BaseModel, Field

from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_core.prompts import PromptTemplate

from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.tools import tool
from langchain_core.messages import HumanMessage

from tavily import TavilyClient
from langchain_tavily import TavilySearch

class Source(BaseModel):
    """Represents a source of information."""
    url: str = Field(..., description="The URL of the source")


class AgentResponse(BaseModel):
    """Represents the response from the agent with answer and sources."""
    answer: str = Field(..., description="The answer provided by the agent")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")
    
# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """Searches the web for the given query and returns the results.
#     Args:
#         query (str): The search query.
#     Returns:
#         str: The search results."""
    
#     print(f"Searching for: {query}")
#     return tavily.search(query=query)


llm = ChatOllama(model="gpt-oss:20b", temperature=0.2)
# llm = ChatGoogleGenerativeAI( model="gemini-2.5-flash", temperature=0.2)

tools = [
    # search,
    TavilySearch()
         ]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

result = agent.invoke({"messages": [HumanMessage(content="What is the weather in Wroclaw?")]})
print(result)