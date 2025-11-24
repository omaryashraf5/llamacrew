#!/usr/bin/env python3
"""Test script to debug the prompt chaining workflow."""

from llamacrew import Agent, Crew, ProcessType, Task
from llamacrew.llama_integration.client_wrapper import LlamaStackAdapter

# Initialize Llama Stack adapter
llama_adapter = LlamaStackAdapter(base_url="http://localhost:8321")

print("✅ LlamaStackAdapter created")
print(f"🦙 Connected to: {llama_adapter.base_url}\n")

# Define specialized agents for each step
researcher = Agent(
    role="Research Specialist",
    goal="Gather comprehensive information on topics",
    backstory="Expert researcher with access to vast knowledge bases",
    memory_enabled=True,
)

outliner = Agent(
    role="Content Outliner",
    goal="Create structured outlines from research",
    backstory="Skilled at organizing information into logical structures",
    memory_enabled=True,
)

writer = Agent(
    role="Content Writer",
    goal="Write engaging content following outlines",
    backstory="Experienced writer who creates clear, engaging content",
    memory_enabled=True,
)

editor = Agent(
    role="Content Editor",
    goal="Polish and refine written content",
    backstory="Detail-oriented editor ensuring quality and clarity",
    memory_enabled=True,
)

# Define sequential tasks (chained dependencies)
research_task = Task(
    description="Research the latest trends in AI agent orchestration",
    agent=researcher,
    expected_output="Comprehensive research findings with key points",
)

outline_task = Task(
    description="Create a detailed outline for a blog post based on the research",
    agent=outliner,
    expected_output="Structured outline with main sections and key points",
    dependencies=[research_task],  # Depends on research
)

writing_task = Task(
    description="Write a 500-word blog post following the outline",
    agent=writer,
    expected_output="Complete draft blog post",
    dependencies=[outline_task],  # Depends on outline
)

editing_task = Task(
    description="Edit and polish the blog post for clarity and engagement",
    agent=editor,
    expected_output="Final polished blog post",
    dependencies=[writing_task],  # Depends on draft
)

# Create crew with sequential process
prompt_chaining_crew = Crew(
    agents=[researcher, outliner, writer, editor],
    tasks=[research_task, outline_task, writing_task, editing_task],
    process=ProcessType.SEQUENTIAL,
    memory=True,  # Automatic context sharing between agents
    verbose=True,
)

print("✅ Prompt Chaining crew created!")
print("📊 Workflow: Research → Outline → Write → Edit\n")

# Execute the prompt chaining workflow
print("🚀 Starting Prompt Chaining workflow...\n")

try:
    result = prompt_chaining_crew.kickoff(llama_adapter=llama_adapter)

    print("\n" + "=" * 60)
    print("✅ Workflow Complete!")
    print("=" * 60)
    print(f"\nFinal Output:\n{result.final_output}")
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback

    traceback.print_exc()
