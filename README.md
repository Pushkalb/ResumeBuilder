# Resume Builder

A modular Python application for parsing and analyzing resumes using LangChain, LangGraph, and Ollama LLMs.

## Project Structure

```
resume_builder/
├── main.py                 # Entry point with example usage
├── models.py              # Pydantic data models
├── llm_setup.py           # LLM configuration and prompts
├── tools.py               # LangChain tools
├── nodes.py               # LangGraph workflow nodes
├── graph_workflow.py      # Main workflow orchestration
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Modules

### models.py
Contains Pydantic models for structured data:
- `Experience`: Individual work experience
- `AllExperiences`: Collection of experiences

### llm_setup.py
LLM configuration and prompt templates:
- Experience parser LLM setup
- Chat agent LLM setup
- System and user prompts

### tools.py
LangChain tools:
- `parse_resume`: Tool for parsing resume text into structured experiences

### nodes.py
LangGraph workflow nodes:
- `run_parse_resume`: Executes resume parsing
- `get_confirmation`: Handles user confirmation
- `chat_node`: Main chat interface
- Helper functions for routing

### graph_workflow.py
Main workflow orchestration:
- Creates the LangGraph workflow
- Defines node connections and edges
- Provides graph visualization

### main.py
Entry point with example usage demonstrating:
- Workflow creation
- Resume parsing
- User interaction simulation

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure Ollama is running with required models:
```bash
ollama pull llama3.2
ollama pull gpt-oss:20b
```

## Usage

Run the application:
```bash
python main.py
```

The application will:
1. Display the workflow graph
2. Demonstrate resume parsing workflow
3. Show example interactions

## Key Features

- **Modular Architecture**: Separated concerns into distinct modules
- **Structured Parsing**: Uses Pydantic for type-safe data models
- **Interactive Workflow**: LangGraph enables complex conversation flows
- **User Confirmation**: Interrupt-based workflow for user feedback
- **Extensible**: Easy to add new tools and nodes

## Workflow

1. User initiates conversation
2. Chat agent responds and can call resume parsing tool
3. Resume is parsed into structured experiences
4. User confirms or provides feedback
5. Workflow continues based on confirmation

## Dependencies

- langchain: Core framework
- langchain-core: Base components
- langchain-ollama: Ollama integration
- langgraph: Graph-based workflows
- pydantic: Data validation
- IPython: Display utilities
