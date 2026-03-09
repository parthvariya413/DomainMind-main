"""
This submodule configures the local LLM for use in the DomainMind pipeline.
"""
from langchain_community.chat_models import ChatOllama

# Speed optimizations: smaller context + limit output = faster inference
# Use a smaller model for noticeably faster answers.
llm = ChatOllama(
    model="qwen2.5:3b",
    base_url="http://localhost:11434",
    streaming=True,
    temperature=0,
    num_ctx=1024,       # Smaller context = faster inference
    num_predict=192,    # Cap response length = faster completion
)
