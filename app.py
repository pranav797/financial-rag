import streamlit as st
from rag_chain import chain, retriever
from langchain_core.messages import HumanMessage, AIMessage
 
st.title("RBC Financial Document Q&A")
st.caption("Answers grounded in RBC's 2025 Annual Report")
 
# Initialise chat history in session state on first run
if "messages" not in st.session_state:
    st.session_state.messages = []
 
# Render existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for s in message["sources"]:
                    st.write(f"Page {s['page']} — {s['snippet']}")
 
# Chat input
question = st.text_input("Ask a question about the document:")
 
if question:
    # Show user message
    with st.chat_message("user"):
        st.write(question)
 
    # Build history from previous messages BEFORE appending current question
    history = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            history.append(AIMessage(content=msg["content"]))
 
    # Now append current question to display history
    st.session_state.messages.append({"role": "user", "content": question})
 
    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = chain.invoke({
                "question": question,
                "chat_history": history,
            })
 
            docs = retriever.invoke(question)
            sources = [
                {
                    "page": doc.metadata["page"],
                    "snippet": doc.page_content[:150] + "..."
                }
                for doc in docs
            ]
 
        st.write(answer)
        with st.expander("Sources"):
            for s in sources:
                st.write(f"Page {s['page']} — {s['snippet']}")
 
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })