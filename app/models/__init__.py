# SQLModel database models
from datetime import datetime
from typing import Optional, Any
from uuid import UUID, uuid4
from sqlalchemy import Column, DateTime, text, JSON
from sqlmodel import Field, SQLModel
from pgvector.sqlalchemy import Vector


class Document(SQLModel, table=True):
    """Single table for storing uploaded file content and embeddings.

    This replaces earlier multi-table approach. Keep fields minimal:
    - id: primary key
    - filename: original filename
    - storage_path: path in storage (Supabase)
    - content: full extracted text
    - metadata: JSON metadata (source, any other attrs)
    - embedding: vector embedding stored using pgvector
    - created_at: timestamp
    """

    __tablename__ = "documents"

    id: UUID = Field(default_factory=uuid4, primary_key=True)
    filename: Optional[str] = Field(default=None)
    storage_path: Optional[str] = Field(default=None)
    content: Optional[str] = Field(default=None)
    document_metadata: Optional[Any] = Field(default=None, sa_column=Column("metadata", JSON))
    embedding: Optional[Any] = Field(default=None, sa_column=Column(Vector(1536)))
    created_at: Optional[datetime] = Field(default_factory=datetime.utcnow, sa_column=Column(DateTime, server_default=text("CURRENT_TIMESTAMP")))