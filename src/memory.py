from langchain_core.chat_history import InMemoryChatMessageHistory

chat_histories = {}

def get_memory(user_id: str):
    if user_id not in chat_histories:
        chat_histories[user_id] = InMemoryChatMessageHistory()
    return chat_histories[user_id]

def clear_memory(user_id: str):
    chat_histories.pop(user_id, None)


# from langchain_core.chat_history import InMemoryChatMessageHistory

# # Store chat history per user session
# chat_histories = {}

# # Maximum messages to keep per user (e.g., 3 Q + 3 A = 6)
# MAX_MESSAGES = 6

# def get_memory(user_id: str) -> InMemoryChatMessageHistory:
#     if user_id not in chat_histories:
#         chat_histories[user_id] = InMemoryChatMessageHistory()
#         return chat_histories[user_id]

#     history = chat_histories[user_id]
#     messages = history.messages

#     # Trim old messages if limit exceeded
#     if len(messages) > MAX_MESSAGES:
#         history.clear()
#         for msg in messages[-MAX_MESSAGES:]:
#             history.add_message(msg)

#     return history

# def clear_memory(user_id: str):
#     chat_histories.pop(user_id, None)
#     print(f"🗑️ Memory cleared for user: {user_id}")