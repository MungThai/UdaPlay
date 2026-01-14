import json
import os
from typing import Any, Dict, List, Optional, Literal
from enum import Enum
from datetime import datetime
# from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI
# from tavily import TavilyClient
from pydantic import BaseModel
from lib.game_tools import Tools


# =============================================================================
# State Machine
# =============================================================================

class AgentState(Enum):
    """States in the agent workflow."""
    RETRIEVE = "retrieve"       # Searching vector database
    EVALUATE = "evaluate"       # Assessing retrieval quality
    WEB_SEARCH = "web_search"   # Falling back to web search
    GENERATE = "generate"       # Generating final response
    DONE = "done"               # Workflow complete


# =============================================================================
# Pydantic Models
# =============================================================================

class AgentResponse(BaseModel):
    """Simple response model used by GameAgent to return results."""
    answer: str
    source: Literal["internal_knowledge", "web_search", "combined"]
    confidence: float
    citations: list[str]
    reasoning: str

    def format_output(self) -> str:
        """Format for display in notebook/CLI."""
        output = f"Answer: \t{self.answer}\n\n"
        output += f"Source: \t\033[1m{self.source.replace('_', ' ').title()} \033[0m\n"
        output += f"Confidence: \t{self.confidence:.2%}\n\n"

        if self.citations:
            output += "Citations:\n"
            for cite in self.citations:
                output += f"\t- {cite}\n"

        output += f"\nReasoning: {self.reasoning}"
        return output


class GameAgent:
    """
    AI agent that answers video game questions using RAG + web search fallback.
    """
  
    PROMPT = """You are a knowledgeable video game research assistant. Your role is to answer questions about video games using the information provided to you.

    Guidelines:
    - Provide accurate, concise answers based on the context given
    - If the information comes from internal knowledge base, cite the game title
    - If the information comes from web search, cite the source URLs
    - For follow-up questions, use conversation context to understand what the user is asking about
    - If you cannot find relevant information, say so clearly

    Always be helpful and informative."""

    def __init__(self, openai_client, tavily_client, collection):
        """Initialize the agent with empty conversation history."""
        self.tools = Tools(tavily_client, collection)
        self.conversation_history: list[dict] = []
        self.reset_conversation()
        
        # Initialize API clients
        self.openai_client = openai_client
        self.tavily_client = tavily_client
        self.collection = collection
     
    def reset_conversation(self):
        """Clear conversation history and start fresh."""
        self.conversation_history = [
            {"role": "system", "content": self.PROMPT}
        ]
    
    def query(self, user_query: str) -> AgentResponse:
        """
        Process a user query through the agent workflow.
        
        Args:
            user_query: Natural language question about video games
            
        Returns:
            AgentResponse with answer, source, confidence, and citations
        """
        if not user_query.strip():
            return AgentResponse(
                answer="Please provide a question about video games.",
                source="internal_knowledge",
                confidence=0.0,
                citations=[],
                reasoning="Empty query received"
            )
        
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_query
        })
        
        # Execute state machine
        state = AgentState.RETRIEVE
        retrieval_result = None
        evaluation_result = None
        web_search_result = None
        
        while state != AgentState.DONE:
            if state == AgentState.RETRIEVE:
                retrieval_result = self.tools.retrieve_game(user_query, max_results=3)
                state = AgentState.EVALUATE
                
            elif state == AgentState.EVALUATE:
                evaluation_result = self.tools.evaluate_retrieval(retrieval_result, user_query)
                if evaluation_result["should_fallback"]:
                    state = AgentState.WEB_SEARCH
                else:
                    state = AgentState.GENERATE
                    
            elif state == AgentState.WEB_SEARCH:
                web_search_result = self.tools.web_search(user_query, max_results=5)
                state = AgentState.GENERATE
                
            elif state == AgentState.GENERATE:
                response = self._generate_response(
                    user_query,
                    retrieval_result,
                    evaluation_result,
                    web_search_result
                )
                state = AgentState.DONE
        
        # Add assistant response to history
        self.conversation_history.append({
            "role": "assistant",
            "content": response.answer
        })
        
        return response
    
    def _generate_response(
        self,
        query: str,
        retrieval_result: dict,
        evaluation_result: dict,
        web_search_result: Optional[dict]
    ) -> AgentResponse:
        """Generate the final response using OpenAI."""
        
        # Build context for the LLM
        context_parts = []
        citations = []
        source = "internal_knowledge"
        
        # Add internal knowledge context if available
        if retrieval_result and retrieval_result.get("documents"):
            context_parts.append("=== Internal Knowledge Base ===")
            for i, (doc, meta) in enumerate(zip(
                retrieval_result["documents"],
                retrieval_result["metadatas"]
            )):
                context_parts.append(f"\nGame {i+1}: {meta.get('title', 'Unknown')}")
                context_parts.append(f"Developer: {meta.get('developer', 'Unknown')}")
                context_parts.append(f"Publisher: {meta.get('publisher', 'Unknown')}")
                context_parts.append(f"Release Date: {meta.get('release_date', 'Unknown')}")
                context_parts.append(f"Platforms: {meta.get('platforms', 'Unknown')}")
                context_parts.append(f"Genre: {meta.get('genre', 'Unknown')}")
                context_parts.append(f"Description: {doc}")
                
                citations.append(f"Internal Knowledge: {meta.get('title', 'Unknown')}")
        
        # Add web search context if used
        if web_search_result and web_search_result.get("results"):
            source = "web_search" if evaluation_result["should_fallback"] else "combined"
            context_parts.append("\n=== Web Search Results ===")
            
            for result in web_search_result["results"][:3]:
                context_parts.append(f"\nSource: {result['title']}")
                context_parts.append(f"URL: {result['url']}")
                context_parts.append(f"Content: {result['content']}")
                
                citations.append(f"[{result['title']}]({result['url']})")
        
        context = "\n".join(context_parts)
        
        # Build messages for OpenAI
        messages = self.conversation_history.copy()
        messages.append({
            "role": "user",
            "content": f"""Based on the following context, please answer the question: "{query}"

{context}
Provide a clear, accurate answer based on the information above. If you're citing web sources, mention the source."""
        })
        
        # Generate response
        try:
        
            completion = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.3,
                max_tokens=500
            )
            
            answer = completion.choices[0].message.content
        except Exception as e:
            answer = f"Error generating response: {str(e)}"
        
        return AgentResponse(
            answer=answer,
            source=source,
            confidence=evaluation_result["confidence"],
            citations=citations[:5],  # Limit to 5 citations
            reasoning=evaluation_result["reason"]
        )


