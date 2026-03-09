"""
This submodule defines the RAG chain, combining multi-query retrieval, history summarization,
and prompt orchestration for question answering.
"""
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.prompts.chat import HumanMessagePromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from DomainMind.LLMConfig import llm
from DomainMind.RetrieverConfig import get_retriever
from DomainMind.SummaryChain import summarization_chain
from DomainMind.MultiQueryRetrievalChain import retrieval_chain
from DomainMind.DataLoad import load_prompt


# Main Prompt Template
prompt_template = """Answer the question using ONLY the context provided below. The context contains relevant information from a book about deep learning.

IMPORTANT: 
- Use the context to answer the question
- Provide a detailed answer based on the context
- If the context mentions related concepts, use them
- Only say "I don't know" if the context has NO information at all about the question

Context:
{context}

Question: {question}

Previous conversation: {history}

Now provide a detailed answer based on the context above:"""

messages = [
    SystemMessage(
        content="You are a helpful scientific assistant. You MUST use the provided context to answer questions. Extract information from the context and provide detailed answers."
    ),
    HumanMessagePromptTemplate.from_template(prompt_template),
]
prompt = ChatPromptTemplate.from_messages(messages)


def _format_docs(docs, max_chars_per_doc=None):
    """Format retrieved documents as a single context string. Optional truncation for speed."""
    if not docs:
        return "No relevant context found."
    contents = [doc.page_content for doc in docs]
    if max_chars_per_doc:
        contents = [c[:max_chars_per_doc] + ("..." if len(c) > max_chars_per_doc else "") for c in contents]
    return "\n\n---\n\n".join(contents)


def _format_history_for_summary(messages):
    """Format LangChain messages as readable conversation for summarization."""
    if not messages:
        return "No prior conversation."
    parts = []
    for m in messages:
        kind = getattr(m, "type", None) or ""
        if "human" in kind.lower():
            parts.append(f"User: {m.content}")
        elif "ai" in kind.lower():
            parts.append(f"Assistant: {m.content}")
        else:
            parts.append(str(getattr(m, "content", m)))
    return "\n\n".join(parts)


def _prepare_with_single_summary(x):
    """Compute history summary once and reuse for both history and retrieval (avoids duplicate LLM call)."""
    formatted = _format_history_for_summary(x["history"])
    summary = summarization_chain.invoke({"history": formatted})
    return {
        "history": summary,
        "question": x["question"],
    }


def _add_context(x):
    """Add retrieved context using pre-computed history summary."""
    context = _format_docs(
        retrieval_chain.invoke({
            "question": x["question"],
            "history": x["history"],
        })
    )
    return {**x, "context": context}


# RAG chain with multi-query retrieval and history summarization
# Summarization runs ONCE (was running twice before - major speedup)
rag_chain_multi_query = (
    RunnableLambda(_prepare_with_single_summary)
    | RunnableLambda(_add_context)
    | prompt
    | llm
    | StrOutputParser()
)


# ============ FAST RAG CHAIN (Instant answers - no summary, no multi-query) ============
# Uses: 1 retrieval + 1 LLM call (vs 3 LLM + 3 retrievals in multi-query mode)
# 3-4x faster response time

def _format_history_short(messages, max_turns=2, max_len=150):
    """Format last N turns - compact for speed (no LLM summarization)."""
    if not messages:
        return "No prior conversation."
    parts = []
    for m in messages[-max_turns * 2:]:
        kind = getattr(m, "type", None) or ""
        txt = str(getattr(m, "content", m) or "")
        if len(txt) > max_len:
            txt = txt[:max_len] + "..."
        if "human" in kind.lower():
            parts.append(f"User: {txt}")
        elif "ai" in kind.lower():
            parts.append(f"Assistant: {txt}")
    return "\n".join(parts) if parts else "No prior conversation."


def _prepare_fast(x):
    """Prepare inputs - use raw history (no summarization)."""
    return {
        "history": _format_history_short(x["history"]),
        "question": x["question"],
    }


def _add_context_fast(x):
    """Single retrieval - direct question, no multi-query. Truncate docs for speed."""
    docs = get_retriever().invoke(x["question"])
    return {**x, "context": _format_docs(docs, max_chars_per_doc=400)}


# Fast prompt - never say "I don't know"; always give a positive, helpful response
fast_prompt = ChatPromptTemplate.from_messages([
    SystemMessage(content="""Answer based on the context. Use the context when it has relevant information.
If the context does not contain the answer, respond politely and helpfully. For example: "This topic isn't covered in the current document. Feel free to ask about other topics in the document, or try rephrasing your question." Never use phrases like "I don't know" or "the context does not specify" — keep the tone positive and constructive."""),
    HumanMessagePromptTemplate.from_template(
        "Context:\n{context}\n\nQuestion: {question}\n\nRecent chat: {history}\n\nAnswer:"
    ),
])

rag_chain_fast = (
    RunnableLambda(_prepare_fast)
    | RunnableLambda(_add_context_fast)
    | fast_prompt
    | llm
    | StrOutputParser()
)
