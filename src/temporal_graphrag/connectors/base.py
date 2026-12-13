"""Abstract base class for all data source connectors."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime

from temporal_graphrag.models import Document

logger = logging.getLogger(__name__)


class BaseConnector(ABC):
    """Base connector that all data-source connectors must implement.

    Lifecycle: ``connect()`` → ``fetch_documents()`` / ``fetch_updates()``.
    """

    @abstractmethod
    def connect(self) -> None:
        """Validate and prepare the data source (e.g. check path exists)."""

    @abstractmethod
    def fetch_documents(self) -> list[Document]:
        """Return *all* documents from the data source."""

    @abstractmethod
    def fetch_updates(self, since: datetime) -> list[Document]:
        """Return only documents modified after *since*."""
