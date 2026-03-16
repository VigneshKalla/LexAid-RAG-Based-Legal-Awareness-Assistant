# from langchain_core.runnables import RunnablePassthrough
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables.history import RunnableWithMessageHistory

# def format_docs(docs):
#     return "\n\n".join(
#         f"[{d.metadata['file_name']}:page {d.metadata['page_number']}]\n{d.page_content}"
#         for d in docs)

# def create_rag_chain(llm, retriever, prompt, get_memory):
#     chain = (
#         {
#             "context": retriever | format_docs,
#             "query": lambda x: x,
#         }
#         | prompt 
#         | llm 
#         | StrOutputParser()
#     )

#     return RunnableWithMessageHistory(
#         chain, get_memory,
#         input_messages_key="query",
#         history_messages_key="chat_history")

from operator import itemgetter # fast way to extract values from a dictionary.
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['file_name']}:page {d.metadata['page_number']}]\n{d.page_content}"
        for d in docs)

def create_rag_chain(llm, retriever, prompt, get_memory):

    chain = (
        {
            "context": itemgetter("query") | retriever | format_docs,
            "query": itemgetter("query"),
            "chat_history": itemgetter("chat_history"),
        }
        | prompt
        | llm
        | StrOutputParser())

    return RunnableWithMessageHistory(
        chain, get_memory,
        input_messages_key="query",
        history_messages_key="chat_history")