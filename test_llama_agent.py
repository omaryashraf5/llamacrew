#!/usr/bin/env python3
"""Debug the LlamaAgent initialization."""

import sys

sys.path.insert(0, "/home/omara/Desktop/llamacrew")

# Patch to see what's happening
from llama_stack_client import Agent as LlamaAgent, LlamaStackClient

client = LlamaStackClient(base_url="http://localhost:8321")

print("Creating LlamaAgent with explicit model...")
llama_agent = LlamaAgent(
    client=client,
    model="ollama/llama3.3:70b",  # Explicit model
    instructions="Test",
    tools=None,
)

print(f"✅ Model attribute: {llama_agent._model}")
print(f"✅ Dir: {[x for x in dir(llama_agent) if 'model' in x.lower()]}")
