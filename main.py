import os
import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field , field_validator
import litellm
from dotenv import load_dotenv

# Load environment variables (.env containing GROQ_API_KEY or GEMINI_API_KEY)
load_dotenv()

# --- 1. LLMOPS & TRACING SETUP ---
#from phoenix.otel import register
#from openinference.instrumentation.litellm import LiteLLMInstrumentor

def custom_tracer(kwargs, response_obj, start_time, end_time):
    latency = round((end_time - start_time).total_seconds(), 2)
    tokens = "N/A"
    if response_obj and hasattr(response_obj, "usage") and response_obj.usage:
        tokens = getattr(response_obj.usage, "total_tokens", "N/A")
    model = kwargs.get("model", "unknown")
    print(f"\n[TRACE] Model: {model} | Latency: {latency}s | Total Tokens: {tokens}")

# Register logger with LiteLLM
litellm.success_callback = [custom_tracer]

# Start local Phoenix observability server
#tracer_provider = register(project_name="qa-agent-harness")
#LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)


# --- 2. HARNESS SCHEMAS & GUARDRAILS ---
class ToolCall(BaseModel):
    tool_name: Optional[str] = Field(default=None, description="Name of tool to execute")
    query: Optional[str] = Field(default=None, description="Query string for the tool")


class AgentDecision(BaseModel):
    thought: str = Field(description="Reasoning about what step to take next")
    tool_call: Optional[ToolCall] = Field(default=None, description="Tool call if needed, otherwise null")
    final_answer: Optional[str] = Field(default=None, description="Final structured response to user")

    @field_validator("tool_call", mode="before")
    @classmethod
    def clean_empty_tool_call(cls, v):
        # Convert empty dicts `{}` or invalid tool calls to None
        if isinstance(v, dict) and not v.get("tool_name"):
            return None
        return v

# --- 3. MOCK TOOL LAYER ---
def kb_search(query: str) -> str:
    """Mock lightweight local Knowledge Base search tool."""
    mock_db = {
        "python": "Python 3.11+ introduces fast asyncio and strict type hints.",
        "harness": "An LLM harness wraps model calls with validation, retry logic, and guardrails.",
        "llmops": "LLMOps covers observability, tracing, evaluation, and prompt lifecycle management."
    }
    for k, v in mock_db.items():
        if k in query.lower():
            return v
    return "No relevant information found in local KB."


TOOLS = {"kb_search": kb_search}


# --- 4. AGENT LOOP WITH HARNESS ---
class QAAgentLoop:
    def __init__(self, model_name: str = "groq/llama-3.3-70b-versatile", max_loops: int = 3):
        self.model_name = model_name
        self.max_loops = max_loops
        #persistent context across interactive chat turns

    #def run(self, user_query: str) -> str:
        self.messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a modern Q&A agent. Follow these strict loop instructions:\n"
                    "1. Break down user query.\n"
                    "2. Decide if you need `kb_search` or if you have enough context.\n"
                    "3. Respond ONLY in valid JSON conforming to: "
                    '{"thought": "...", "tool_call": {"tool_name": "...", "query": "..."} or null, "final_answer": "..."}\n'
    "IMPORTANT: If no tool call is needed, set `tool_call` to null (not {})."

                )
            }
        ]

    def run(self,user_query:str)->str:
            
            #apprend user query to persistent history
        self.messages.append({"role": "user", "content": user_query})
        

        # Execution Loop
        for step in range(self.max_loops):
            print(f"\n--- [ Loop Cycle {step + 1} ] ---")

            # LLM Call via LiteLLM Gateway
            response = litellm.completion(
                model=self.model_name,
                messages=self.messages,
                response_format={"type": "json_object"},
                temperature=0.1
            )
            raw_content = response.choices[0].message.content

            # Harness Input Validation Layer
            try:
                decision = AgentDecision.model_validate_json(raw_content)
                print(f"Thought: {decision.thought}")
            except Exception as e:
                print(f"[Harness Warning] Output schema validation failed: {e}")
                self.messages.append({"role": "user", "content": "Error: Return valid JSON adhering to schema."})
                continue

            # Termination Condition
            if decision.final_answer:
                print("\n[Final Answer Reached]")
                return decision.final_answer

            # Tool Loop Execution
            if decision.tool_call:
                tool_fn = TOOLS.get(decision.tool_call.tool_name)
                if tool_fn:
                    tool_result = tool_fn(decision.tool_call.query)
                    print(f"Executed Tool [{decision.tool_call.tool_name}]: {tool_result}")
                    self.messages.append({"role": "assistant", "content": raw_content})
                    self.messages.append({"role": "user", "content": f"Tool Result: {tool_result}"})
                else:
                    self.messages.append({"role": "user", "content": "Tool not found."})

        return "Agent reached maximum loop limit without final answer."


# --- 5. EXECUTION ---
if __name__ == "__main__":
    agent = QAAgentLoop(model_name="groq/llama-3.3-70b-versatile")
    #result = agent.run("Explain what an LLM harness is and why it is useful.")
    #print(f"\nResult:\n{result}")
    print("\n==================================================")
    print("🤖 Agent CLI Ready! Type 'exit' or 'quit' to end.")
    print("==================================================\n")

    while True:
        try:
            user_input = input("\nAsk a question: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                print("\nGoodbye!")
                break

            result = agent.run(user_input)
            print(f"\n💡 Answer:\n{result}")

        except KeyboardInterrupt:
            print("\nSession ended.")
            break

    