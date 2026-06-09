from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

# Load the existing vectors from disk
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(
    collection_name="rbc_docs",
    embedding_function=embeddings,
    persist_directory="chroma_db",
)

# Create a retriever (mmr search -> fetch 15 semantically viable candidates then select 5 most diverse out of that set)
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 8, "fetch_k": 24}
)

# Format retrieved docs into a single context string
def format_docs(docs):
    formatted = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata['page']
        formatted.append(f"[{i}] (page {page})\n{doc.page_content}")
    return "\n\n".join(formatted)

# Define the prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", 
     """
        You are a financial risk analyst assistant.
        Answer the question using ONLY the context provided below.
        If the context does not contain enough information, say so - do not speculate.

        Context:
        {context}
    """),
    ("placeholder", "{chat_history}"),
    ("human", "{question}"),
])

# Set up the LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Query rewriter — rewrites follow-up questions into standalone search queries
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """Given the conversation history and a follow-up question, 
rewrite the follow-up question to be a fully standalone question that 
captures the original intent without needing the conversation history.
If the question is already standalone, return it unchanged.
Return ONLY the rewritten question, nothing else."""),
    ("placeholder", "{chat_history}"),
    ("human", "Follow-up question: {question}"),
])

rewriter = rewrite_prompt | llm | StrOutputParser()

# Full chain with query rewriting + memory
chain = (
    RunnablePassthrough.assign(
        standalone=lambda x: rewriter.invoke({
            "question": x["question"],
            "chat_history": x.get("chat_history", [])
        })
    )
    | RunnablePassthrough.assign(
        context=lambda x: format_docs(retriever.invoke(x["standalone"]))
    )
    | RunnablePassthrough.assign(
        answer=prompt | llm | StrOutputParser()
    )
    | (lambda x: x["answer"])
)

retrieval_chain = (
    RunnablePassthrough.assign(
        context=lambda x: format_docs(retriever.invoke(x["question"])),
        sources=lambda x: retriever.invoke(x["question"])
    )
    | RunnablePassthrough.assign(
        answer=prompt | llm | StrOutputParser()
    )
)

if __name__ == "__main__":
    question = "How does RBC manage credit risk?"
    answer = chain.invoke({"question": question, "chat_history": []})
    print(answer)