import pytest

from rag_assistant.chunking import chunk_documents
from rag_assistant.documents import Document
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.index import HybridIndex

DOCS = [
    Document(
        "storms", "Lightning forms when charge separates inside thunderstorm clouds.", "Storms"
    ),
    Document(
        "sensors", "Field mills measure the atmospheric electric field near the ground.", "Sensors"
    ),
    Document("radar", "Doppler radar estimates rainfall rate and wind speed in storms.", "Radar"),
    Document(
        "cooking", "Simmer the lentils with cumin, turmeric and garlic for twenty minutes.", "Dal"
    ),
]


@pytest.fixture
def index(tmp_path):
    idx = HybridIndex(tmp_path / "index", HashingEmbedder())
    idx.build(chunk_documents(DOCS, max_words=50, overlap_words=10))
    yield idx
    idx.close()
