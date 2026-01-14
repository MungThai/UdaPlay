
from typing import Optional
from pydantic import BaseModel, Field


class Messages(BaseModel):
    """A game entry in the knowledge base."""
    title: str
    developer: str
    publisher: str
    release_date: str
    platforms: list[str]
    genre: str
    description: Optional[str] = ""

    def searchable_text(self) -> str:
        """Combine fields for vector embedding."""
        return (
            f"{self.title}. {self.description} "
            f"Genre: {self.genre}. "
            f"Developer: {self.developer}. "
            f"Publisher: {self.publisher}."
        )

    def extract_metadata(self) -> dict:
        """Extract metadata for ChromaDB filtering."""
        return {
            "title": self.title,
            "developer": self.developer,
            "publisher": self.publisher,
            "release_date": self.release_date,
            "platforms": ", ".join(self.platforms),
            "genre": self.genre
        }
