#!/usr/bin/env python3
"""Quick test to see if model change took effect."""

import sys

sys.path.insert(0, "/home/omara/Desktop/llamacrew")

from llamacrew.llama_integration.client_wrapper import LlamaStackAdapter
from llamacrew import Agent

adapter = LlamaStackAdapter(base_url="http://localhost:8321")
agent = Agent(
    role="Test Agent",
    goal="Test",
    backstory="Test",
    llm_config={},  # Use default model
)

print(f"Creating Llama agent...")
llama_agent = adapter._get_or_create_llama_agent(agent)
print(f"✅ Model being used: {llama_agent._model}")
