import os
from typing import Dict, Any, List, Optional
import time


class Tools:

    def __init__(self, tavily_client, collection) -> None:
        self.tavily_client = tavily_client
        self.collection = collection


    def retrieve_game(self, query: str, max_results: int = 3) -> dict:
        """
        Search the vector database for game information.
        
        Args:
            query: Natural language search query
            max_results: Number of results to return (default 3)
        
        Returns:
            dict with keys: documents, metadatas, distances, ids
        """

        results = self.collection.query(
            query_texts = [query],
            n_results = max_results
        )
        
        return {
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else [],
            "ids": results["ids"][0] if results["ids"] else []
        }


    def evaluate_retrieval(self, retrieval_result: dict, query: str) -> dict:
        """
        Assess the quality of retrieved results.
        
        Args:
            retrieval_result: Output from retrieve_game
            query: Original user query for context
        
        Returns:
            dict with keys: confidence, should_fallback, top_score, reason
        """

        # Handle empty results
        if not retrieval_result.get("documents"):
            return {
                "confidence": 0.0,
                "should_fallback": True,
                "top_score": 0.0,
                "reason": "No documents retrieved from knowledge base"
            }
        
        distances = retrieval_result["distances"]
        
        # Convert distances to similarity scores (cosine distance to similarity)
        similarity_scores = [1 - d for d in distances]
        
        top_score = similarity_scores[0]
        avg_score = sum(similarity_scores) / len(similarity_scores)
        
        # Calculate gap between top result and second result
        gap = similarity_scores[0] - similarity_scores[1] if len(similarity_scores) > 1 else 0
        
        confidence = (0.5 * top_score) + (0.3 * avg_score) + (0.2 * min(gap / 0.3, 1.0))
        
        # Determine if we should fallback to web search
        should_fallback = confidence < 0.6
        
        if confidence >= 0.6:
            reason = f"High confidence match found (top similarity: {top_score:.2f})"
        else:
            reason = f"Low confidence - top similarity {top_score:.2f} below threshold, web search recommended"
        
        return {
            "confidence": round(confidence, 3),
            "should_fallback": should_fallback,
            "top_score": round(top_score, 3),
            "reason": reason
        }


    def web_search(self, query: str, max_results: int = 5) -> dict:
        """
        Search the web for game information via Tavily.
        
        Args:
            query: Search query
            max_results: Maximum results to return (default 5)
        
        Returns:
            dict with keys: results, query, error
        """
        # Add gaming context to query
        enhanced_query = f"video game {query}"
        
        # Retry logic with exponential backoff
        max_retries = 3
        
        for attempt in range(max_retries):
            try:
                response = self.tavily_client.search(
                    query=enhanced_query,
                    max_results=max_results,
                    search_depth="basic"
                )
                
                results = []
                for result in response.get("results", []):
                    results.append({
                        "title": result.get("title", ""),
                        "url": result.get("url", ""),
                        "content": result.get("content", ""),
                        "score": result.get("score", 0.0)
                    })
                
                return {
                    "results": results,
                    "query": enhanced_query,
                    "error": None
                }
                
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1, 2, 4 seconds
                    time.sleep(wait_time)
                else:
                    return {
                        "results": [],
                        "query": enhanced_query,
                        "error": f"Web search failed after {max_retries} attempts: {str(e)}"
                    }

    def recommend_similar(self, game_title: str, max_results: int = 3) -> dict:
        """
        Find games similar to the given title by genre and developer.
        
        Args:
            game_title: Title of the game to find similar games for
            max_results: Number of recommendations to return (default 3)
        
        Returns:
            dict with keys: source_game, source_genre, recommendations, error
        """
        # Step 1: Find the source game by title
        all_games = self.collection.get(include=["metadatas"])
        
        source_meta = None
        for meta in all_games["metadatas"]:
            if meta.get("title", "").lower() == game_title.lower():
                source_meta = meta
                break
        
        # Handle game not found
        if source_meta is None:
            return {
                "source_game": game_title,
                "source_genre": None,
                "recommendations": [],
                "error": f"Game '{game_title}' not found in database"
            }
        
        source_genre = source_meta["genre"]
        source_developer = source_meta["developer"]
        
        # Step 2: Find similar games by genre using semantic search
        similar_results = self.collection.query(
            query_texts=[f"Games similar to {game_title} in the {source_genre} genre"],
            n_results=max_results + 1,  # +1 to account for excluding source
            where={"genre": source_genre}
        )
        
        # Step 3: Filter out source game and format results
        recommendations = []
        for meta, dist in zip(
            similar_results["metadatas"][0] if similar_results["metadatas"] else [],
            similar_results["distances"][0] if similar_results["distances"] else []
        ):
            if meta["title"].lower() != game_title.lower():
                similarity_score = 1 - dist
                
                # Build reason string
                reason = f"Same genre ({source_genre})"
                if meta["developer"] == source_developer:
                    reason += f" and same developer ({source_developer})"
                
                recommendations.append({
                    "title": meta["title"],
                    "developer": meta["developer"],
                    "genre": meta["genre"],
                    "similarity_score": round(similarity_score, 3),
                    "reason": reason
                })
        
        return {
            "source_game": game_title,
            "source_genre": source_genre,
            "recommendations": recommendations[:max_results],
            "error": None
        }
