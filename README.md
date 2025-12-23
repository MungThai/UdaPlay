# UdaPlay - AI Research Agent Project
---
## Project Overview
UdaPlay is an AI research agent for the video game industry. This project is divided into two main parts that will help you build a sophisticated AI agent capable of answering questions about video games using both local knowledge and web searches.

## Project Structure

### Part 1: RAG (Retrieval-Augmented Generation) Pipeline
In this part, you'll build a Vector Database using ChromaDB to store and retrieve video game information efficiently.

Key tasks:
- Set up a ChromaDB vector database
- Process and embed game data from JSON files
- Implement semantic search functionality
- Create a reusable vector store manager

### Part 2: Agent Implementation
Build an intelligent agent that combines local knowledge with web search capabilities.

- Build an agent with three core tools:
  - `retrieve_game`: Search the vector database
  - `evaluate_retrieval`: Assess the quality
  - `game_web_search`: Fall back to web searche
- Implement a state machine for agent workflow
- Create a reporting system for clear output

## Requirements 
---
### Environment Setup
Create a `.env` file with the following API keys:
```
  OPENAI_API_KEY="YOUR_KEY"
  CHROMA_OPENAI_API_KEY="YOUR_KEY"
  TAVILY_API_KEY="YOUR_KEY"
```

### Project Dependencies
- python>=3.11
- chromadb>=1.0.4
- openai>=1.73.0
- pydantic>=2.11.3
- python-dotenv>=1.1.0
- tavily-python>=0.5.4

### Directory Structure
```

udaplay/
├── games/           # JSON files with game data
├── lib/             # Custom library implementations
│   ├── llm.py       # LLM abstractions
│   ├── messages.py  # Message handling
|   ├── ...
│   └── tooling.py   # Tool implementations
├── Udaplay_01_solution_project.ipynb  # Part 1 RAG
└── Udaplay_02_solution_project.ipynb  # Part 2 Agent implementation
|__ .env              # API keys

## Getting Started

1. Create and activate a virtual environment
2. Install required dependencies
3. Set up your `.env` file with necessary API keys
4. Follow the notebooks in order:
   - Complete Part 1 to set up your vector database
   - Complete Part 2 to implement the AI agent

## Testing Your Implementation

After completing both parts, test your agent with questions like:
- "Who developed FIFA 21?",
- "When was God of War Ragnarok released?",
- "What platform was Pokémon Read launched on?",
- "What is Rockstar Games working on right now?"

## Advanced Features

After completing the basic implementation, you can enhance your agent with:
- Long-term memory capabilities
- Additional tools and capabilities
