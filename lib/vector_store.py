import json
import os
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from chromadb.api.models.Collection import Collection as ChromaCollection
from openai import OpenAI
from tavily import TavilyClient
from dotenv import load_dotenv
from lib.messages import Messages


class VectorStore:
    
    def __init__(self) -> None:

        load_dotenv()
        
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        if not self.OPENAI_API_KEY: 
            raise ValueError("OPENAI_API_KEY not found in environment variables.")
        os.environ["OPENAI_API_KEY"] = self.OPENAI_API_KEY
        assert os.getenv("OPENAI_API_KEY") == self.OPENAI_API_KEY, "Failed to set OPENAI_API_KEY in environment."
        
        self.openai_client = OpenAI(api_key = self.OPENAI_API_KEY)        
        self.TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
        if not self.TAVILY_API_KEY: 
            raise ValueError("TAVILY_API_KEY not found in environment variables.")
        self.tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

        
    def create_get_chromadb_collection(
            self, 
            collection_name: str = 'udaplay', 
            persist_directory: str = './chromadb' ,
            delete_colllection: bool = False) -> ChromaCollection:
        
        """Initialize the vector store manager
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
        """
        self.collection_name = collection_name

        # Initialize ChromaDB client
        self.chroma_client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        try:
            if delete_colllection:
                self.chroma_client.delete_collection(name='udaplay')
                print('Existing "udaplay" collection deleted for fresh start.')
        except:
            pass

        # Initialize embedding model
        self.embedding_model = embedding_functions.OpenAIEmbeddingFunction(
            api_key = self.OPENAI_API_KEY,
            model_name = "text-embedding-3-small"
        )

        try:
            self.collection = self.chroma_client.get_collection(
                name = collection_name,
                embedding_function = self.embedding_model)
        except Exception:  # Catch any exception when collection doesn't exist
            self.collection = self.chroma_client.create_collection(
                name = collection_name,
                embedding_function = self.embedding_model,
                metadata={"description": "Game data collection for RAG pipeline"}
            )
    
        return self.collection


    def load_game_data(self, json_file: str = 'data/games.json') -> list:
        """Load game data from JSON files into the vector store
        
        Args:
            json_files: List of paths to JSON files containing game data
        """
        json_file = os.path.abspath(json_file)
        
        with open(json_file, 'r', encoding='utf-8') as f:
            game_data = json.load(f)

        return game_data


    def validate_game_data(self, game_data: list) -> List[Messages]:
       
        """Validate game data structure"""
        games: list[Messages] = []
        for game in game_data:
            try:
                game = Messages(**game)
                games.append(game)
            except Exception as e:
                print(f"Error processing game data: {e}")
        return games


    def add_game_data(self, game_data: List[Messages]) -> None:
        """Add validated game data to the vector store"""
        documents = []
        embeddings = []
        metadatas = []
        ids = []

        for i, game in enumerate(game_data):
            text_content = game.searchable_text()
            metadata = game.extract_metadata()

            # Generate embedding
            embedding = self._generate_embedding(text_content)

            documents.append(text_content)
            embeddings.append(embedding)
            metadatas.append(metadata)
            ids.append(f"game_{i}_{game.title.replace(' ', '_').lower()}")
            
        # Add to collection
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )



    def semantic_search(self, query: str, max_results: int = 3) -> dict:
        """
        Search the game knowledge base using semantic search.
        
        Args:
            query: Natural language search query
            max_results: Number of results to return
        
        Returns:
            Dictionary with documents, metadatas, distances, and ids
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


    def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text using OpenAI's embedding model
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding
        """
        response = self.openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        
        return response.data[0].embedding
 

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection
        
        Returns:
            Dictionary with collection statistics
        """
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "total_documents": count,
            "status": "active" if count > 0 else "empty"
        }
    
    def reset_collection(self) -> None:
        """Reset the collection (delete all data)"""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Game data collection for RAG pipeline"}
        )
