
# memory_demo.py
# Block 10 — Version 1: Memory with history typed by hand
# Demonstrates how the model remembers previous messages
# because WE resend the conversation history.

# Run: python memory_demo.py

import truststore
truststore.inject_into_ssl()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

# Connect to Groq
model = ChatGroq(model="openai/gpt-oss-120b",temperature=0.3)

# Define prompt with conversation history
prompt = ChatPromptTemplate.from_messages([("system", "You are a friendly tutor."),MessagesPlaceholder("history"),("human", "{question}"),])
# Create LangChain chain
chain = prompt | model

# Manually provide previous conversation history
history = [HumanMessage(content="My name is Aarav."),AIMessage(content="Hi Aarav! Nice to meet you.")]

# Ask a question using the previous history
answer = chain.invoke({"history": history,"question": "What's my name?"})

print("AI Response:")
print(answer.content)

