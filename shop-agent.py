from typing import List
from pydantic import BaseModel, Field

from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_core.prompts import PromptTemplate
from langchain.chat_models import init_chat_model

from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from tavily import TavilyClient
from langchain_tavily import TavilySearch

from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "gpt-oss:20b"

@tool
def get_product_price(product:str) -> float:
    """Looks up the price of a product in the catalog and returns the price as a float."""

    print (f" >> Executing get_product_price(product={product})")
    # Mock implementation for demonstration purposes
    prices = {
        "laptop": 999.99,
        "smartphone": 699.99,
        "headphones": 199.99,
        "tablet": 499.99
    }
    return prices.get(product, 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Applies a discount to the given price based on the discount tier and returns the final price as a float.
    Available discount tiers: bronze, silver, gold."""

    print (f" >> Executing apply_discount(price={price}, discount_tier={discount_tier})")

    discount_percentage = {
        "bronze": 5,
        "silver": 10,  
        "gold": 20
    }
    discount = discount_percentage.get(discount_tier, 0)
    final_price = round(price * (1 - discount / 100), 2)
    return final_price

# === Agent loop ===

@traceable(name="Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    # llm = init_chat_model(model="gpt-oss:20b", temperature=0.0)

    llm = init_chat_model(
    "gpt-oss:20b",
    model_provider="ollama",
    temperature=0.0
)

    llm_with_tools = llm.bind_tools(tools)

    print (f"Question: {question}")
    print("="*50)

    messages = [
        SystemMessage(
            content="You are a helpful assistant that can answer questions about product prices and apply discounts. "
                    "You have access to the following tools: get_product_price(product) and apply_discount(price, discount_tier). "
                    "STRICT RULES - you must follow these rules: \n" \
                    "1. NEVER guess prices or discounts. " \
                    "You MUST call get_product_price() to get the price of a product first."
                    "2. You MUST call apply_discount() to apply a discount AFTER getting the price from get_product_price(). " \
                    "Do not apply discounts to prices you have guessed or made up. " \
                    "3. NEVER calculate prices or discounts yourself. " \
                    "4. ALWAYS use the tools provided to get accurate information. " \
                    "5. If you cannot find the price of a product, respond with 'Product not found'" \
                    "6. If you cannot find the discount tier, ask a user to provide a valid discount tier (bronze, silver, gold)."
        ),
        HumanMessage(content=question)
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"Iteration {iteration}:")
        # ai_message = llm_with_tools.invoke({"messages": messages})
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"\n Model response: {ai_message.content}")
            return ai_message.content
        
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_id = tool_call.get("id")

        print(f"[Tool Call]: {tool_name} with args {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not found.")
        
        observation = tool_to_use.invoke(tool_args)
        print(f"[Tool Result]: {observation}")

        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_id))
    
    print("Max iterations reached without a final answer.")
    return None


if __name__ == "__main__":
    print("AGENT STARTED")
    result = run_agent("What is the price of a laptop with a gold discount?")