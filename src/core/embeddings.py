
import re
import time
import threading
from typing import Any, List

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from utils.logger import logger


# Shared rate limiter across embedding pipeline instances
_embedding_lock = threading.Lock()
_last_embedding_time = 0.0

# Conservative pacing for Gemini free tier
BATCH_SIZE = 10
BATCH_INTERVAL = 10
MAX_RETRIES = 5


class EmbeddingPipeline:
    """
    Handles document chunking and Gemini embedding generation
    with rate limiting and automatic retry handling.
    """

    def __init__(
        self,
        model_name: str = None,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.model_name = model_name or settings.EMBEDDING_MODEL

        self.embedding_model = GoogleGenerativeAIEmbeddings(
            model=self.model_name,
            api_key=settings.GOOGLE_API_KEY
        )

        logger.info(
            f"Initialized embedding pipeline using model: {self.model_name}"
        )

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        """Splits documents into smaller textual chunks."""

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        chunks = splitter.split_documents(documents)

        logger.info(
            f"Split {len(documents)} documents into {len(chunks)} chunks."
        )

        return chunks

    def _get_retry_delay(self, error: Exception, attempt: int) -> float:
        """
        Extracts Google's suggested retry delay.
        Uses exponential backoff if the delay is unavailable.
        """

        error_text = str(error)

        # Match messages such as:
        # retry in 52.55s
        # retryDelay: '52s'
        match = re.search(
            r"(?:retry in|retryDelay['\"]?\s*:\s*['\"]?)\s*(\d+(?:\.\d+)?)s?",
            error_text,
            re.IGNORECASE
        )

        if match:
            return float(match.group(1)) + 1

        return min(5 * (2 ** attempt), 60)
        
        
    def embed_chunks(
        self,
        chunks: List[Any],
        batch_size: int = BATCH_SIZE
    ) -> np.ndarray:
        """
        Generates embeddings in batches with shared rate limiting,
        exponential backoff and automatic retries.
        """

        global _last_embedding_time

        if not chunks:
            logger.info("No chunks provided for embedding.")
            return np.empty((0, 0), dtype="float32")

        texts = [
            getattr(chunk, "page_content", str(chunk))
            for chunk in chunks
        ]

        logger.info(
            f"Generating embeddings for {len(texts)} chunks."
        )

        all_embeddings = []

        total_batches = (
            len(texts) + batch_size - 1
        ) // batch_size

        for i in range(0, len(texts), batch_size):

            batch = texts[i:i + batch_size]

            batch_number = i // batch_size + 1

            success = False

            for attempt in range(MAX_RETRIES):

                try:

                    # Shared pacing across pipeline instances
                    with _embedding_lock:

                        elapsed = time.monotonic() - _last_embedding_time

                        wait_time = max(
                            0,
                            BATCH_INTERVAL - elapsed
                        )

                        if wait_time > 0:
                            logger.info(
                                f"Rate limiter: waiting {wait_time:.2f}s."
                            )
                            time.sleep(wait_time)

                        batch_embeddings = (
                            self.embedding_model.embed_documents(batch)
                        )

                        _last_embedding_time = time.monotonic()

                    all_embeddings.extend(batch_embeddings)

                    success = True

                    logger.info(
                        f"Batch {batch_number}/{total_batches} "
                        f"successfully embedded."
                    )

                    break

                except Exception as e:

                    error_text = str(e).upper()

                    if (
                        "429" in error_text
                        or "RESOURCE_EXHAUSTED" in error_text
                    ):

                        if attempt == MAX_RETRIES - 1:
                            logger.error(
                                f"Batch {batch_number} failed after "
                                f"{MAX_RETRIES} attempts: {e}"
                            )
                            raise

                        wait_time = self._get_retry_delay(
                            e,
                            attempt
                        )

                        logger.warning(
                            f"Gemini rate limit reached. "
                            f"Retrying batch {batch_number} "
                            f"in {wait_time:.2f} seconds."
                        )

                        time.sleep(wait_time)

                    else:
                        logger.error(
                            f"Embedding generation failed: {e}"
                        )
                        raise

            if not success:
                raise RuntimeError(
                    f"Failed to generate embeddings for batch {batch_number}."
                )

        logger.info(
            f"Successfully generated {len(all_embeddings)} embeddings."
        )

        return np.array(
            all_embeddings,
            dtype="float32"
        )