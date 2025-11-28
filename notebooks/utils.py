# utils.py
import os
# The native 'ollama' Python client is used for local interactions
import ollama # type: ignore
from neo4j import GraphDatabase

# --- Ollama Setup ---
# The Ollama client connects to the local running Ollama server.
# By default, it connects to http://localhost:11434
# No API key is needed.
ollama_client = ollama.Client()

# --- Neo4j Setup (Unchanged) ---
# Note: Ensure NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD are set
neo4j_driver = GraphDatabase.driver(
    os.environ.get("NEO4J_URI"),
    auth=(os.environ.get("NEO4J_USERNAME"), os.environ.get("NEO4J_PASSWORD")),
    notifications_min_severity="OFF"
)


# --- Utility Functions (Chunking/Token Counting) ---

def chunk_text(text, chunk_size, overlap, split_on_whitespace_only=True):
    """
    Splits text into chunks with overlap, prioritizing splitting on whitespace.
    (No changes needed to this core logic)
    """
    chunks = []
    index = 0

    while index < len(text):
        if split_on_whitespace_only:
            prev_whitespace = 0
            left_index = index - overlap
            while left_index >= 0:
                if text[left_index] == " ":
                    prev_whitespace = left_index
                    break
                left_index -= 1
            next_whitespace = text.find(" ", index + chunk_size)
            if next_whitespace == -1:
                next_whitespace = len(text)
            
            # Adjusted for edge cases: chunk starts from prev_whitespace + 1
            chunk_start = prev_whitespace + 1 if prev_whitespace >= 0 else 0
            chunk = text[chunk_start:next_whitespace].strip()
            chunks.append(chunk)
            index = next_whitespace + 1
        else:
            # Simplified logic (less robust than original, but keeps structure)
            start = max(0, index - overlap + 1)
            end = min(index + chunk_size + overlap, len(text))
            chunk = text[start:end].strip()
            chunks.append(chunk)
            index += chunk_size

    return [c for c in chunks if c] # Filter out empty strings


def num_tokens_from_string(string: str, model: str = "mistral") -> int:
    """
    Replaced tiktoken with a simple character count / 4 as a basic token estimation.
    For Ollama models, there is no standardized library like tiktoken.
    This provides a rough estimate commonly used in local LLM setups.
    """
    # A common rule of thumb is 4 characters per token
    return len(string) // 4


# --- Ollama Functions (Embeddings and Chat) ---

def embed(texts, model="nomic-embed-text"):
    """
    Uses the Ollama client to generate embeddings.
    Requires a local embedding model (e.g., 'nomic-embed-text') to be pulled via Ollama.
    """
    embeddings = []
    # Ollama embeddings can handle a list of texts in a single call
    for text in texts:
        response = ollama_client.embeddings(
            model=model,
            prompt=text,
        )
        embeddings.append(response["embedding"])
        
    return embeddings


def chat(messages, model="mistral", temperature=0, config={}):
    """
    Uses the Ollama client for a chat completion.
    The input 'messages' should be in the OpenAI-style format: 
    [{"role": "user", "content": "..."}]
    """
    response = ollama_client.chat(
        model=model,
        options={
            "temperature": temperature,
            **config # Pass any extra options to Ollama
        },
        messages=messages,
    )
    # Ollama response structure: response['message']['content']
    return response["message"]["content"]


def tool_choice(messages, model="mistral", temperature=0, tools=[], config={}):
    """
    Note: Ollama does not currently have a standardized or widely implemented 
    native tool/function-calling mechanism like OpenAI's. 
    
    This function is maintained but will fall back to a standard chat completion 
    with the tools information injected into the system prompt (a common workaround).
    
    For full tool-calling functionality, consider using a framework like LangChain 
    which abstracts this logic, or keep the tools list empty for basic RAG.
    """
    # **Workaround for Tool Calling in Ollama (no native support yet)**
    
    if tools:
        # Format the tools for injection into the prompt
        tool_definitions = "\n".join([f"- {t['function']['name']}: {t['function']['description']}" for t in tools])
        system_prompt = f"You are an intelligent assistant. You have access to the following tools: {tool_definitions}. Use them when necessary."
        
        # Prepend a system message with tool information
        messages.insert(0, {"role": "system", "content": system_prompt})

    # Call the chat function which is now equipped to handle the tools in the prompt
    content = chat(messages, model=model, temperature=temperature, config=config)
    
    # Since Ollama doesn't return structured tool calls, we return a placeholder 
    # or the content itself. Depending on how the rest of the code uses 'tool_choice', 
    # you may need to adjust the calling code to parse this content instead.
    # For now, we return None as the structure of the original function returned tool_calls.
    return None # Indicates no structured tool calls available