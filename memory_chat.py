
# memory_chat.py
# Block 10 — Version 2: Automatic conversation memory
# History starts empty and builds after every conversation turn.
#
# Run: python memory_chat.py
# Type 'quit' or 'exit' to stop.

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
prompt = ChatPromptTemplate.from_messages([("system","You are a friendly assistant. ""Use the conversation history to stay consistent."),
    MessagesPlaceholder("history"),("human", "{question}"),])

chain = prompt | model

# Starts EMPTY — no hardcoded conversation
history = []

print("Chat with the bot (type 'quit' to exit).")

while True:

    question = input("You: ")

    if question.strip().lower() in {"quit", "exit"}:
        print("Chat ended.")
        break

    if not question.strip():
        continue

    # Send previous conversation history + current question
    answer = chain.invoke({"history": history,"question": question}).content
    print("Bot:", answer)
    # Store current question and AI response
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))
    print(f"(history now has {len(history)} messages)")

