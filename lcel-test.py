import os

from dotenv import load_dotenv
load_dotenv()

from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# from typing import TypedDict, Annotated
# import operator
# from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage
# from langchain.agents import create_agent
# from langchain.chat_models import init_chat_model
# from langsmith import traceable

prompt = ChatPromptTemplate.from_template(
    "Tell me a joke about {topic}."
)

model = ChatOllama(model="gpt-oss:20b", temperature=0.2)

output_parser = StrOutputParser()

chain = prompt | model | output_parser
result = chain.invoke(input={"topic": "DevOps engineers"})
print(result)