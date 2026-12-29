
# agent.py
# Block 11 — AI Agent with Groq + Python tool + loop

import json
import os
import truststore
truststore.inject_into_ssl()

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "openai/gpt-oss-120b"

# Our shop database
PRICES = {
    "shoes": 799,
    "hat": 399,
    "bag": 1420,
    "shorts": 1299,
    "pants": 1699
}


# Step 1: Python tool
def get_price(item):
    print(f"🔧 Tool called: get_price({item})")

    price = PRICES.get(item.lower())

    if price is None:
        return f"{item} is not available in our shop."

    return f"The price of {item} is ₹{price}."


# Step 2: Tool description
tools = [{
    "type": "function",
    "function": {
        "name": "get_price",
        "description": "Get the price of a shop item.",
        "parameters": {
            "type": "object",
            "properties": {
                "item": {
                    "type": "string",
                    "description": "Shop item name"
                }
            },
            "required": ["item"],
            "additionalProperties": False
        }
    }
}]


# Step 3: Agent loop
def agent(user_message):

    messages = [
        {
            "role": "system",
            "content": (
                "You are a friendly shopping assistant. "
                "Keep answers short and concise. "
                "Use the get_price tool when a user asks about prices."
            )
        },
        {"role": "user", "content": user_message}
    ]

    # Allow multiple tool calls if required
    for _ in range(5):

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        msg = response.choices[0].message

        # No tool requested: return final answer
        if not msg.tool_calls:
            return msg.content or "I couldn't generate a response."

        # Add assistant tool-call message to history
        messages.append(msg.model_dump(exclude_none=True))

        # Execute each requested tool
        for call in msg.tool_calls:

            args = json.loads(call.function.arguments)

            if call.function.name == "get_price":
                result = get_price(args["item"])
            else:
                result = "Unknown tool requested."

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result
            })

    return "I couldn't complete the request after several tool calls."


# Step 4: Test the agent
if __name__ == "__main__":

    print("AI Shopping Assistant")
    print("---------------------")

    print("Agent:", agent("How much are the shoes?"))
    print("Agent:", agent("Hi! What can you help with?"))
