"""Weighted TextRank implementation for review summarization."""

import logging
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import re

import numpy as np
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import networkx as nx


logger = logging.getLogger(__name__)


@dataclass
class SentenceInfo:
    """Information about a sentence."""
    
    text: str
    position: int
    length: int
    review_id: str
    stars: int
    timestamp: str
    usefulness_score: float = 0.0
    sentiment_scores: Dict[str, float] = None
    
    def __post_init__(self):
        if self.sentiment_scores is None:
            self.sentiment_scores = {}


class WeightedTextRank:
    """Weighted TextRank for extractive summarization."""
    
    def __init__(
        self,
        sentence_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        alpha: float = 0.7,
        damping: float = 0.85,
        max_iterations: int = 100,
        convergence_threshold: float = 1e-4,
        min_sentence_length: int = 10,
        max_sentence_length: int = 200
    ):
        """
        Initialize WeightedTextRank.
        
        Args:
            sentence_model: Model name for sentence embeddings
            alpha: Weight for importance vs usefulness (importance * alpha + usefulness * (1-alpha))
            damping: Damping factor for PageRank
            max_iterations: Maximum iterations for PageRank
            convergence_threshold: Convergence threshold for PageRank
            min_sentence_length: Minimum sentence length to consider
            max_sentence_length: Maximum sentence length to consider
        """
        self.alpha = alpha
        self.damping = damping
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.min_sentence_length = min_sentence_length
        self.max_sentence_length = max_sentence_length
        
        # Load sentence transformer model
        try:
            self.sentence_model = SentenceTransformer(sentence_model)
            logger.info(f"Loaded sentence model: {sentence_model}")
        except Exception as e:
            logger.warning(f"Failed to load sentence model {sentence_model}: {e}")
            self.sentence_model = None
        
        # Initialize jieba for Chinese text processing
        jieba.initialize()
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for better sentence splitting."""
        # Clean up text
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        text = re.sub(r'[^\u4e00-\u9fff\w\s.,!?;:，。！？；：]', '', text)  # Keep Chinese chars and basic punctuation
        return text.strip()
    
    def split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Chinese sentence endings
        sentence_endings = r'[。！？；]'
        
        # Split by sentence endings
        sentences = re.split(sentence_endings, text)
        
        # Clean and filter sentences
        cleaned_sentences = []
        for sent in sentences:
            sent = sent.strip()
            if (len(sent) >= self.min_sentence_length and 
                len(sent) <= self.max_sentence_length):
                cleaned_sentences.append(sent)
        
        return cleaned_sentences
    
    def extract_sentences_from_reviews(self, reviews: List[Dict[str, Any]]) -> List[SentenceInfo]:
        """Extract sentences from reviews with metadata."""
        sentences = []
        
        for review in reviews:
            text = self.preprocess_text(review["text"])
            review_sentences = self.split_sentences(text)
            
            for i, sent_text in enumerate(review_sentences):
                sentence_info = SentenceInfo(
                    text=sent_text,
                    position=i,
                    length=len(sent_text),
                    review_id=review.get("review_id", ""),
                    stars=review.get("stars", 3),
                    timestamp=review.get("timestamp", ""),
                    usefulness_score=review.get("usefulness_score", 0.0)
                )
                sentences.append(sentence_info)
        
        logger.info(f"Extracted {len(sentences)} sentences from {len(reviews)} reviews")
        return sentences
    
    def compute_sentence_embeddings(self, sentences: List[SentenceInfo]) -> np.ndarray:
        """Compute sentence embeddings."""
        texts = [sent.text for sent in sentences]
        
        if self.sentence_model is not None:
            try:
                embeddings = self.sentence_model.encode(texts)
                logger.info(f"Computed embeddings using {self.sentence_model}")
                return embeddings
            except Exception as e:
                logger.warning(f"Failed to compute embeddings: {e}")
        
        # Fallback to TF-IDF
        logger.info("Using TF-IDF as fallback for embeddings")
        
        # Tokenize with jieba
        tokenized_texts = []
        for text in texts:
            tokens = list(jieba.cut(text))
            tokenized_texts.append(' '.join(tokens))
        
        vectorizer = TfidfVectorizer(max_features=1000, stop_words=None)
        embeddings = vectorizer.fit_transform(tokenized_texts).toarray()
        
        return embeddings
    
    def build_similarity_graph(self, embeddings: np.ndarray) -> np.ndarray:
        """Build similarity graph between sentences."""
        similarity_matrix = cosine_similarity(embeddings)
        
        # Set diagonal to 0 (no self-similarity)
        np.fill_diagonal(similarity_matrix, 0)
        
        return similarity_matrix
    
    def compute_usefulness_weights(self, sentences: List[SentenceInfo]) -> np.ndarray:
        """Compute usefulness weights for sentences."""
        weights = np.array([sent.usefulness_score for sent in sentences])
        
        # Normalize to [0, 1]
        if weights.max() > weights.min():
            weights = (weights - weights.min()) / (weights.max() - weights.min())
        else:
            weights = np.ones_like(weights)
        
        return weights
    
    def weighted_pagerank(self, similarity_matrix: np.ndarray, 
                         usefulness_weights: np.ndarray) -> np.ndarray:
        """Compute weighted PageRank scores."""
        n = similarity_matrix.shape[0]
        
        if n == 0:
            return np.array([])
        
        # Create graph
        G = nx.from_numpy_array(similarity_matrix)
        
        # Add usefulness as node attribute
        for i, weight in enumerate(usefulness_weights):
            G.nodes[i]['usefulness'] = weight
        
        # Compute PageRank with personalization based on usefulness
        try:
            personalization = {i: weight for i, weight in enumerate(usefulness_weights)}
            pagerank_scores = nx.pagerank(
                G,
                alpha=self.damping,
                personalization=personalization,
                max_iter=self.max_iterations,
                tol=self.convergence_threshold
            )
            
            scores = np.array([pagerank_scores[i] for i in range(n)])
            
        except Exception as e:
            logger.warning(f"PageRank failed: {e}. Using simple weighted scores.")
            
            # Fallback: simple weighted combination
            importance_scores = similarity_matrix.sum(axis=1)
            importance_scores = importance_scores / importance_scores.max() if importance_scores.max() > 0 else importance_scores
            
            scores = self.alpha * importance_scores + (1 - self.alpha) * usefulness_weights
        
        return scores
    
    def rank_sentences(self, sentences: List[SentenceInfo]) -> List[Tuple[SentenceInfo, float]]:
        """Rank sentences using weighted TextRank."""
        if not sentences:
            return []
        
        logger.info(f"Ranking {len(sentences)} sentences")
        
        # Compute embeddings
        embeddings = self.compute_sentence_embeddings(sentences)
        
        # Build similarity graph
        similarity_matrix = self.build_similarity_graph(embeddings)
        
        # Compute usefulness weights
        usefulness_weights = self.compute_usefulness_weights(sentences)
        
        # Compute weighted PageRank scores
        scores = self.weighted_pagerank(similarity_matrix, usefulness_weights)
        
        # Combine sentences with scores
        ranked_sentences = list(zip(sentences, scores))
        
        # Sort by score (descending)
        ranked_sentences.sort(key=lambda x: x[1], reverse=True)
        
        logger.info(f"Completed sentence ranking")
        return ranked_sentences
    
    def select_summary_sentences(self, ranked_sentences: List[Tuple[SentenceInfo, float]], 
                                max_sentences: int = 5, 
                                max_length: int = 300,
                                diversity_threshold: float = 0.7) -> List[SentenceInfo]:
        """Select sentences for summary with diversity constraint."""
        if not ranked_sentences:
            return []
        
        selected = []
        selected_embeddings = []
        total_length = 0
        
        # Get embeddings for selected sentences
        all_sentences = [sent for sent, _ in ranked_sentences]
        all_embeddings = self.compute_sentence_embeddings(all_sentences)
        
        for i, (sentence, score) in enumerate(ranked_sentences):
            if len(selected) >= max_sentences:
                break
            
            if total_length + sentence.length > max_length:
                break
            
            # Check diversity with already selected sentences
            if selected_embeddings:
                current_embedding = all_embeddings[i:i+1]
                similarities = cosine_similarity(current_embedding, selected_embeddings)[0]
                
                if similarities.max() > diversity_threshold:
                    continue  # Skip similar sentences
            
            selected.append(sentence)
            selected_embeddings.append(all_embeddings[i])
            total_length += sentence.length
        
        logger.info(f"Selected {len(selected)} sentences for summary (total length: {total_length})")
        return selected
    
    def generate_extractive_summary(self, reviews: List[Dict[str, Any]], 
                                   max_sentences: int = 5,
                                   max_length: int = 300) -> Dict[str, Any]:
        """Generate extractive summary from reviews."""
        
        # Extract sentences
        sentences = self.extract_sentences_from_reviews(reviews)
        
        if not sentences:
            return {
                "summary_sentences": [],
                "summary_text": "",
                "total_sentences": 0,
                "selected_sentences": 0,
                "total_length": 0
            }
        
        # Rank sentences
        ranked_sentences = self.rank_sentences(sentences)
        
        # Select diverse sentences
        selected_sentences = self.select_summary_sentences(
            ranked_sentences, max_sentences, max_length
        )
        
        # Create summary text
        summary_text = "。".join(sent.text for sent in selected_sentences)
        if summary_text and not summary_text.endswith('。'):
            summary_text += '。'
        
        return {
            "summary_sentences": [
                {
                    "text": sent.text,
                    "score": score,
                    "review_id": sent.review_id,
                    "stars": sent.stars,
                    "usefulness_score": sent.usefulness_score
                }
                for sent, score in ranked_sentences if sent in selected_sentences
            ],
            "summary_text": summary_text,
            "total_sentences": len(sentences),
            "selected_sentences": len(selected_sentences),
            "total_length": len(summary_text),
            "config": {
                "alpha": self.alpha,
                "max_sentences": max_sentences,
                "max_length": max_length
            }
        }


def create_textrank_summarizer(config: Dict[str, Any] = None) -> WeightedTextRank:
    """Create TextRank summarizer with configuration."""
    
    default_config = {
        "sentence_model": "paraphrase-multilingual-MiniLM-L12-v2",
        "alpha": 0.7,
        "damping": 0.85,
        "max_iterations": 100,
        "convergence_threshold": 1e-4,
        "min_sentence_length": 10,
        "max_sentence_length": 200
    }
    
    if config:
        default_config.update(config)
    
    return WeightedTextRank(**default_config)
