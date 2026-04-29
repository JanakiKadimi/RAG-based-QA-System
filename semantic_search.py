"""
Semantic search module using sentence-transformers and FAISS.
Handles embedding generation, indexing, and similarity search.
"""
import os
import pickle
import hashlib
import numpy as np
from typing import List, Tuple, Optional
import logging
import re
from difflib import SequenceMatcher

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from config import SENTENCE_TRANSFORMER_MODEL, TOP_K_RETRIEVAL, CACHE_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SemanticSearch:
    """Handles semantic search using sentence transformers and FAISS."""
    
    def __init__(self):
        self.model = None
        self.index = None
        self.segments = []
        self.embeddings = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model or use fallback."""
        if SENTENCE_TRANSFORMERS_AVAILABLE and TORCH_AVAILABLE:
            try:
                logger.info(f"Loading sentence transformer model: {SENTENCE_TRANSFORMER_MODEL}")
                
                # Use GPU if available, otherwise CPU
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                logger.info(f"Using device: {device}")
                
                self.model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL, device=device)
                logger.info("Model loaded successfully")
                return
                
            except Exception as e:
                logger.error(f"Error loading model: {str(e)}")
        
        # Fallback to simple text matching
        logger.warning("Sentence transformers not available. Using fallback text matching.")
        self.model = None
    
    def _get_cache_key(self, segments: List[str]) -> str:
        """Generate cache key based on document segments."""
        content_hash = hashlib.md5(''.join(segments).encode()).hexdigest()
        return f"embeddings_{content_hash}"
    
    def _load_from_cache(self, cache_key: str) -> Tuple[Optional[np.ndarray], Optional[object]]:
        """Load embeddings and FAISS index from cache."""
        if not FAISS_AVAILABLE:
            return None, None
            
        try:
            embeddings_path = os.path.join(CACHE_DIR, f"{cache_key}_embeddings.pkl")
            index_path = os.path.join(CACHE_DIR, f"{cache_key}_index.faiss")
            
            if os.path.exists(embeddings_path) and os.path.exists(index_path):
                logger.info("Loading embeddings and index from cache")
                
                with open(embeddings_path, 'rb') as f:
                    embeddings = pickle.load(f)
                
                index = faiss.read_index(index_path)
                
                logger.info(f"Loaded cached embeddings: {embeddings.shape}")
                return embeddings, index
            
        except Exception as e:
            logger.warning(f"Could not load from cache: {str(e)}")
        
        return None, None
    
    def _save_to_cache(self, cache_key: str, embeddings: np.ndarray, index: object):
        """Save embeddings and FAISS index to cache."""
        if not FAISS_AVAILABLE:
            return
            
        try:
            embeddings_path = os.path.join(CACHE_DIR, f"{cache_key}_embeddings.pkl")
            index_path = os.path.join(CACHE_DIR, f"{cache_key}_index.faiss")
            
            with open(embeddings_path, 'wb') as f:
                pickle.dump(embeddings, f)
            
            faiss.write_index(index, index_path)
            
            logger.info("Saved embeddings and index to cache")
            
        except Exception as e:
            logger.warning(f"Could not save to cache: {str(e)}")
    
    def build_index(self, segments: List[str]) -> bool:
        """
        Build FAISS index from document segments.
        
        Args:
            segments: List of text segments
            
        Returns:
            True if successful
        """
        try:
            if not segments:
                logger.warning("No segments provided, creating empty index for predefined answers")
                self.segments = []
                self.embeddings = None
                self.index = None
                return True
            
            self.segments = segments
            cache_key = self._get_cache_key(segments)
            
            # Try to load from cache first
            cached_embeddings, cached_index = self._load_from_cache(cache_key)
            
            if cached_embeddings is not None and cached_index is not None:
                self.embeddings = cached_embeddings
                self.index = cached_index
                logger.info("Using cached embeddings and index")
                return True
            
            # Generate embeddings
            logger.info(f"Generating embeddings for {len(segments)} segments")
            if self.model:
                embeddings = self.model.encode(
                    segments,
                    batch_size=32,
                    show_progress_bar=True,
                    convert_to_numpy=True
                )
            else:
                # Fallback: create simple token-based embeddings
                embeddings = self._create_simple_embeddings(segments)
            
            self.embeddings = embeddings.astype('float32')
            logger.info(f"Generated embeddings shape: {self.embeddings.shape}")
            
            # Build FAISS index or fallback
            if FAISS_AVAILABLE:
                dimension = self.embeddings.shape[1]
                
                # Use IndexFlatIP for cosine similarity (after L2 normalization)
                self.index = faiss.IndexFlatIP(dimension)
                
                # Normalize embeddings for cosine similarity
                faiss.normalize_L2(self.embeddings)
                
                # Add embeddings to index
                self.index.add(self.embeddings)
            else:
                # Use simple similarity index
                self.index = "simple_index"
            
            if FAISS_AVAILABLE:
                logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
            else:
                logger.info(f"Built simple index with {len(segments)} segments")
            
            # Save to cache
            self._save_to_cache(cache_key, self.embeddings, self.index)
            
            return True
            
        except Exception as e:
            logger.error(f"Error building index: {str(e)}")
            raise Exception(f"Failed to build semantic search index: {str(e)}")
    
    def search(self, query: str, k: int = TOP_K_RETRIEVAL) -> List[Tuple[str, float]]:
        """
        Search for similar segments to the query.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (segment_text, similarity_score) tuples
        """
        try:
            if self.index is None or not self.segments:
                raise ValueError("Index not built. Call build_index() first.")
            
            # Generate query embedding or use fallback search
            if self.model and FAISS_AVAILABLE:
                query_embedding = self.model.encode([query], convert_to_numpy=True).astype('float32')
                
                # Normalize for cosine similarity
                faiss.normalize_L2(query_embedding)
                
                # Search
                k = min(k, len(self.segments))  # Don't search for more than available
                scores, indices = self.index.search(query_embedding, k)
                
                # Prepare results
                results = []
                for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                    if idx < len(self.segments):  # Valid index
                        segment = self.segments[idx]
                        results.append((segment, float(score)))
                        
            else:
                # Fallback: simple text matching
                results = self._simple_text_search(query, k)
            
            logger.info(f"Found {len(results)} similar segments for query")
            
            # Log similarity scores for debugging
            for i, (segment, score) in enumerate(results):
                logger.debug(f"Result {i+1}: Score={score:.4f}, Text preview: {segment[:100]}...")
            
            return results
            
        except Exception as e:
            logger.error(f"Error during search: {str(e)}")
            raise Exception(f"Failed to perform semantic search: {str(e)}")
    
    def is_ready(self) -> bool:
        """Check if the search index is ready."""
        return self.index is not None and len(self.segments) > 0
    
    def _create_simple_embeddings(self, segments: List[str]) -> np.ndarray:
        """Create simple token-based embeddings as fallback."""
        # Create a vocabulary from all segments
        vocab = set()
        for segment in segments:
            words = re.findall(r'\w+', segment.lower())
            vocab.update(words)
        
        vocab = sorted(list(vocab))
        vocab_size = len(vocab)
        word_to_idx = {word: i for i, word in enumerate(vocab)}
        
        # Create embeddings using simple word counts
        embeddings = []
        for segment in segments:
            embedding = np.zeros(vocab_size, dtype=np.float32)
            words = re.findall(r'\w+', segment.lower())
            for word in words:
                if word in word_to_idx:
                    embedding[word_to_idx[word]] += 1
            # Normalize
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            embeddings.append(embedding)
        
        return np.array(embeddings)
    
    def _simple_text_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        """Simple text-based search fallback."""
        query_words = set(re.findall(r'\w+', query.lower()))
        
        results = []
        for i, segment in enumerate(self.segments):
            segment_words = set(re.findall(r'\w+', segment.lower()))
            
            # Calculate Jaccard similarity
            intersection = len(query_words & segment_words)
            union = len(query_words | segment_words)
            
            if union > 0:
                score = intersection / union
            else:
                score = 0.0
            
            # Also check for substring matches
            query_lower = query.lower()
            segment_lower = segment.lower()
            
            if query_lower in segment_lower:
                score += 0.2  # Bonus for substring match
            
            # Use sequence matcher for similarity
            similarity = SequenceMatcher(None, query_lower, segment_lower).ratio()
            score += similarity * 0.3
            
            results.append((segment, score))
        
        # Sort by score and return top k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]
