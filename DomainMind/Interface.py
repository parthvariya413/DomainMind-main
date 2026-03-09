"""
This submodule provides Gradio interface functions for the DomainMind RAG QA chatbot,
including streaming and non-streaming response handlers and document upload.
"""
import gradio as gr
from langchain_core.messages import HumanMessage, AIMessage
from DomainMind.RAGChain import rag_chain_multi_query, rag_chain_fast
from DomainMind.OutputProcess import split_think_and_answer, get_thought
from DomainMind.UploadProcessor import process_uploaded_document
from DomainMind.OutputProcess import remove_details_blocks


def rag_qa_multi_query_final(message, history):
    """
    Non-streaming version of the RAG QA function.

    This function processes a user message and conversation history to generate a response
    using the RAG chain. It converts the Gradio history format to LangChain format,
    invokes the RAG chain, extracts thought and answer parts, and returns the final response.

    Args:
        message (str): The user's input message.
        history (list): List of previous conversation turns. Can be tuples or dicts.

    Returns:
        str: The assistant's response.
    """
    try:
        # Validate message
        if not message:
            return "Please provide a valid question."
        
        message = str(message).strip()
        if not message:
            return "Please provide a valid question."
        
        # Convert Gradio history format to LangChain message format
        history_langchain_format = []
        
        # Handle None or empty history
        if not history:
            history = []
        
        # Handle both tuple format [(user_msg, assistant_msg), ...] and dict format [{"role": ..., "content": ...}, ...]
        for turn in history:
            try:
                if turn is None:
                    continue
                    
                if isinstance(turn, tuple) and len(turn) >= 2:
                    # Tuple format: (user_msg, assistant_msg)
                    user_msg, assistant_msg = turn[0], turn[1]
                    if user_msg and str(user_msg).strip():
                        history_langchain_format.append(HumanMessage(content=str(user_msg).strip()))
                    if assistant_msg and str(assistant_msg).strip():
                        cleaned_content = remove_details_blocks(str(assistant_msg).strip())
                        if cleaned_content:
                            history_langchain_format.append(AIMessage(content=cleaned_content))
                elif isinstance(turn, dict):
                    # Dict format: {"role": ..., "content": ...}
                    role = turn.get("role", "")
                    content = turn.get("content", "")
                    if role == "user" and content and str(content).strip():
                        history_langchain_format.append(HumanMessage(content=str(content).strip()))
                    elif role == "assistant" and content and str(content).strip():
                        cleaned_content = remove_details_blocks(str(content).strip())
                        if cleaned_content:
                            history_langchain_format.append(AIMessage(content=cleaned_content))
            except Exception as e:
                # Skip malformed history entries - don't break the whole conversation
                continue

        # Pass both current message and history to the chain (using fast chain for instant answers)
        response = rag_chain_fast.invoke(
            {"history": history_langchain_format, "question": message}
        )
        
        if not response:
            return "I received an empty response. Please try again."
        
        thought = get_thought(response)
        final_answer = split_think_and_answer(response)

        if thought:
            # Add collapsible section with the <think> content
            final_answer = f"<details><summary><b>🤔 Thinking</b></summary><pre>{thought}</pre></details>\n\n{final_answer}"
        
        # If answer is empty or just "I don't know", try to provide a helpful response
        if not final_answer or final_answer.strip().lower() in ["i don't know.", "i don't know"]:
            return "I'm having trouble finding the exact answer in the provided context. Could you try rephrasing your question or asking about a more specific topic?"
        
        return final_answer
        
    except Exception as e:
        import traceback
        error_msg = f"❌ Error: {str(e)}"
        # Log full error for debugging but return user-friendly message
        print(f"Error in rag_qa_multi_query_final: {traceback.format_exc()}")
        return error_msg


def rag_qa_multi_query_streaming(message, history):
    """
    Streaming version of the RAG QA function.

    This function processes a user message and conversation history to generate a streamed response
    using the RAG chain. It converts the Gradio history format to LangChain format,
    streams the response from the RAG chain, processes <think> tags, and yields chunks of the response.

    Args:
        message (str): The user's input message.
        history (list): List of previous conversation turns. Can be tuples (user, assistant) or dicts.

    Yields:
        str: Chunks of the assistant's response.
    """
    if not message:
        yield "Please provide a valid question."
        return
    message = str(message).strip()
    if not message:
        yield "Please provide a valid question."
        return

    # Convert Gradio history format to LangChain message format
    history_langchain_format = []
    if not history:
        history = []
    
    # Handle both tuple format [(user_msg, assistant_msg), ...] and dict format [{"role": ..., "content": ...}, ...]
    for turn in history:
        if isinstance(turn, tuple) and len(turn) == 2:
            # Tuple format: (user_msg, assistant_msg)
            user_msg, assistant_msg = turn
            if user_msg:
                history_langchain_format.append(HumanMessage(content=str(user_msg)))
            if assistant_msg:
                cleaned_content = remove_details_blocks(str(assistant_msg))
                history_langchain_format.append(AIMessage(content=cleaned_content))
        elif isinstance(turn, dict):
            # Dict format: {"role": ..., "content": ...}
            if turn.get("role") == "user":
                history_langchain_format.append(HumanMessage(content=turn.get("content", "")))
            elif turn.get("role") == "assistant":
                cleaned_content = remove_details_blocks(turn.get("content", ""))
                history_langchain_format.append(AIMessage(content=cleaned_content))
    
    try:
        processed_full_output = ""

        # Stream the response per token and process <think> tags
        for chunk in rag_chain_fast.stream(
            {"history": history_langchain_format, "question": message}
        ):
            if "<think>" in chunk:
                chunk = chunk.replace("<think>", "Reasoning:")
            if "</think>" in chunk:
                chunk = chunk.replace("</think>", "End of Reasoning\n")
            processed_full_output += chunk
            yield processed_full_output

        # Replace negative "I don't know" type responses with a positive message
        _lower = processed_full_output.strip().lower()
        if not _lower or "i don't know" in _lower or "the context does not" in _lower or "the context provided does not" in _lower:
            yield "This topic isn't covered in the current document. Feel free to ask about other topics in the document, or try rephrasing your question."
    except Exception as e:
        yield f"❌ Error: {str(e)}"


def _handle_upload(file):
    """Wrapper for upload processor - returns status message for UI."""
    if file is None:
        return ""
    ok, msg = process_uploaded_document(file)
    return f"✓ {msg}" if ok else f"✗ {msg}"


def launch_interface():
    """
    Launches the Gradio interface for the DomainMind RAG QA chatbot.
    Includes document upload: new document replaces old, vectordb updates automatically.
    """
    with gr.Blocks(title="DomainMind") as demo:
        gr.Markdown("# DomainMind\n*Powered by RAG + Qwen3:8B*")

        with gr.Tabs():
            with gr.Tab("Chat"):
                chat = gr.ChatInterface(
                    fn=rag_qa_multi_query_streaming,
                    title="",
                    description="Ask questions about your document.",
                )
            with gr.Tab("Upload document"):
                file_upload = gr.File(label="Add document (PDF) — new document replaces previous")
                upload_status = gr.Textbox(label="Status", interactive=False)

        file_upload.change(
            _handle_upload,
            inputs=[file_upload],
            outputs=[upload_status],
        )

    demo.launch(share=False, inbrowser=True)
