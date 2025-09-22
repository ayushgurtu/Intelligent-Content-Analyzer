import os
import re
import math
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from langchain_core.documents import Document
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from sentence_transformers import CrossEncoder
import shutil

NLTK_DATA_DIR = "/tmp/nltk_data"
os.makedirs(NLTK_DATA_DIR, exist_ok=True)
nltk.data.path.append(NLTK_DATA_DIR)

# Download necessary resources
resources = ["punkt", "stopwords", "wordnet"]
for r in resources:
    try:
        nltk.data.find(f"{'tokenizers' if r=='punkt' else 'corpora'}/{r}")
    except LookupError:
        nltk.download(r, download_dir=NLTK_DATA_DIR, quiet=True)

# Patch for punkt_tab
punkt_dir = os.path.join(NLTK_DATA_DIR, "tokenizers", "punkt")
punkt_tab_dir = os.path.join(NLTK_DATA_DIR, "tokenizers", "punkt_tab")
if not os.path.exists(punkt_tab_dir):
    shutil.copytree(punkt_dir, punkt_tab_dir)

class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.reranker = CrossEncoder(model_name)

    def rerank(self, query: str, docs: List[Dict[str, Any]], top_k: int = 5):
        pairs = [(query, d["text"]) for d in docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_k]]

# # Download required NLTK data
# try:
#     nltk.data.find('tokenizers/punkt')
#     nltk.data.find('corpora/stopwords')
#     nltk.data.find('corpora/wordnet')
# except LookupError:
#     import ssl
#     try:
#         _create_unverified_https_context = ssl._create_unverified_context
#     except AttributeError:
#         pass
#     else:
#         ssl._create_default_https_context = _create_unverified_https_context
#     nltk.download('punkt', download_dir=NLTK_DATA_DIR, quiet=True)
#     nltk.download('stopwords', download_dir=NLTK_DATA_DIR, quiet=True)
#     nltk.download('wordnet', download_dir=NLTK_DATA_DIR, quiet=True)


@dataclass
class ResponseScore:
    """Container for response scoring metrics."""
    relevance_score: float
    coherence_score: float
    completeness_score: float
    confidence_score: float
    overall_score: float
    detailed_metrics: Dict[str, Any]


class ResponseScorer:
    """Comprehensive scoring system for RAG responses."""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for analysis."""
        if not text:
            return ""
        
        # Convert to lowercase and remove special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
        
        # Tokenize and lemmatize
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        
        return ' '.join(tokens)
    
    def _calculate_relevance_score(self, query: str, response: str, contexts: List[Dict[str, Any]]) -> float:
        """Calculate relevance score based on query-response similarity and context usage."""
        if not response or not query:
            return 0.0
        
        # Preprocess texts
        query_processed = self._preprocess_text(query)
        response_processed = self._preprocess_text(response)
        
        if not query_processed or not response_processed:
            return 0.0
        
        # TF-IDF similarity between query and response
        try:
            corpus = [query_processed, response_processed]
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus)
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        except:
            similarity = 0.0
        
        # Context utilization score
        context_utilization = self._calculate_context_utilization(response, contexts)
        
        # Combine scores (70% similarity, 30% context utilization)
        relevance_score = 0.7 * similarity + 0.3 * context_utilization
        
        return min(1.0, max(0.0, relevance_score))
    
    def _calculate_context_utilization(self, response: str, contexts: List[Dict[str, Any]]) -> float:
        """Calculate how well the response utilizes the provided contexts."""
        if not contexts or not response:
            return 0.0
        
        response_lower = response.lower()
        context_texts = [ctx.get('text', '').lower() for ctx in contexts]
        
        # Calculate overlap between response and contexts
        total_overlap = 0
        total_context_length = 0
        
        for context_text in context_texts:
            if not context_text:
                continue
                
            # Simple word overlap calculation
            response_words = set(response_lower.split())
            context_words = set(context_text.split())
            
            overlap = len(response_words.intersection(context_words))
            total_overlap += overlap
            total_context_length += len(context_words)
        
        if total_context_length == 0:
            return 0.0
        
        utilization_score = total_overlap / total_context_length
        return min(1.0, utilization_score)
    
    def _calculate_coherence_score(self, response: str) -> float:
        """Calculate coherence score based on response structure and flow."""
        if not response:
            return 0.0
        
        sentences = sent_tokenize(response)
        if len(sentences) < 2:
            return 0.5  # Single sentence gets moderate score
        
        # Sentence length consistency
        sentence_lengths = [len(sent.split()) for sent in sentences]
        length_variance = np.var(sentence_lengths) if len(sentence_lengths) > 1 else 0
        length_consistency = 1.0 / (1.0 + length_variance / 100)  # Normalize variance
        
        # Transition word presence
        transition_words = ['however', 'therefore', 'furthermore', 'moreover', 'additionally', 
                          'consequently', 'meanwhile', 'similarly', 'conversely', 'finally']
        transition_count = sum(1 for word in transition_words if word in response.lower())
        transition_score = min(1.0, transition_count / 3)  # Normalize to max 1.0
        
        # Response structure (presence of key elements)
        structure_elements = ['answer', 'explanation', 'example', 'conclusion']
        structure_score = sum(1 for element in structure_elements 
                            if any(word in response.lower() for word in element.split())) / len(structure_elements)
        
        # Combine coherence factors
        coherence_score = (0.4 * length_consistency + 
                          0.3 * transition_score + 
                          0.3 * structure_score)
        
        return min(1.0, max(0.0, coherence_score))
    
    def _calculate_completeness_score(self, query: str, response: str) -> float:
        """Calculate completeness score based on how well the response addresses the query."""
        if not query or not response:
            return 0.0
        
        query_lower = query.lower()
        response_lower = response.lower()
        
        # Extract question words and key terms
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'which']
        query_question_words = [word for word in question_words if word in query_lower]
        
        # Check if response addresses question type
        question_type_score = 0.0
        if 'what' in query_lower and ('is' in response_lower or 'are' in response_lower):
            question_type_score += 0.25
        if 'how' in query_lower and ('by' in response_lower or 'through' in response_lower):
            question_type_score += 0.25
        if 'why' in query_lower and ('because' in response_lower or 'due to' in response_lower):
            question_type_score += 0.25
        if 'when' in query_lower and any(word in response_lower for word in ['time', 'date', 'period', 'during']):
            question_type_score += 0.25
        
        # Key term coverage
        query_terms = [word for word in query_lower.split() 
                      if word not in question_words and len(word) > 3]
        covered_terms = sum(1 for term in query_terms if term in response_lower)
        term_coverage = covered_terms / len(query_terms) if query_terms else 0.5
        
        # Response length adequacy
        word_count = len(response.split())
        length_score = min(1.0, word_count / 50)  # Normalize to reasonable length
        
        # Combine completeness factors
        completeness_score = (0.4 * question_type_score + 
                           0.4 * term_coverage + 
                           0.2 * length_score)
        
        return min(1.0, max(0.0, completeness_score))
    
    def _calculate_confidence_score(self, response: str, contexts: List[Dict[str, Any]]) -> float:
        """Calculate confidence score based on source reliability and response certainty."""
        if not response:
            return 0.0
        
        # Source diversity and reliability
        source_scores = []
        for ctx in contexts:
            source = ctx.get('source', 'unknown')
            score = ctx.get('score', 0.0)
            
            # Higher score for more reliable sources
            if 'pdf' in source.lower() or 'document' in source.lower():
                source_reliability = 0.8
            elif 'web' in source.lower() or 'url' in source.lower():
                source_reliability = 0.6
            else:
                source_reliability = 0.5
            
            # Combine source reliability with similarity score
            source_scores.append(source_reliability * (1.0 - score))  # Lower distance = higher confidence
        
        avg_source_confidence = np.mean(source_scores) if source_scores else 0.5
        
        # Response certainty indicators
        certainty_indicators = ['definitely', 'certainly', 'clearly', 'obviously', 'undoubtedly']
        uncertainty_indicators = ['maybe', 'perhaps', 'possibly', 'might', 'could', 'unclear']
        
        certainty_count = sum(1 for indicator in certainty_indicators if indicator in response.lower())
        uncertainty_count = sum(1 for indicator in uncertainty_indicators if indicator in response.lower())
        
        certainty_score = (certainty_count - uncertainty_count) / max(1, len(response.split()) / 20)
        certainty_score = max(0.0, min(1.0, 0.5 + certainty_score))
        
        # Combine source confidence with response certainty
        confidence_score = 0.6 * avg_source_confidence + 0.4 * certainty_score
        
        return min(1.0, max(0.0, confidence_score))
    
    def score_response(self, query: str, response: str, contexts: List[Dict[str, Any]]) -> ResponseScore:
        """Calculate comprehensive response scores."""
        if not response:
            return ResponseScore(0.0, 0.0, 0.0, 0.0, 0.0, {})
        
        # Calculate individual scores
        relevance_score = self._calculate_relevance_score(query, response, contexts)
        coherence_score = self._calculate_coherence_score(response)
        completeness_score = self._calculate_completeness_score(query, response)
        confidence_score = self._calculate_confidence_score(response, contexts)
        
        # Calculate weighted overall score
        weights = {
            'relevance': 0.35,
            'coherence': 0.25,
            'completeness': 0.25,
            'confidence': 0.15
        }
        
        overall_score = (weights['relevance'] * relevance_score +
                        weights['coherence'] * coherence_score +
                        weights['completeness'] * completeness_score +
                        weights['confidence'] * confidence_score)
        
        # Detailed metrics for analysis
        detailed_metrics = {
            'word_count': len(response.split()),
            'sentence_count': len(sent_tokenize(response)),
            'context_count': len(contexts),
            'avg_context_score': np.mean([ctx.get('score', 0.0) for ctx in contexts]) if contexts else 0.0,
            'source_diversity': len(set(ctx.get('source', 'unknown') for ctx in contexts)),
            'response_length_adequacy': min(1.0, len(response.split()) / 100),
            'technical_terms': len([word for word in response.split() if len(word) > 8]),
            'question_answering_indicators': sum(1 for word in ['answer', 'explanation', 'solution', 'result'] 
                                              if word in response.lower())
        }
        
        return ResponseScore(
            relevance_score=relevance_score,
            coherence_score=coherence_score,
            completeness_score=completeness_score,
            confidence_score=confidence_score,
            overall_score=overall_score,
            detailed_metrics=detailed_metrics
        )
    
    def rank_responses(self, query: str, responses: List[Tuple[str, List[Dict[str, Any]]]]) -> List[Tuple[str, ResponseScore]]:
        """Rank multiple responses by their scores."""
        scored_responses = []
        
        for response, contexts in responses:
            score = self.score_response(query, response, contexts)
            scored_responses.append((response, score))
        
        # Sort by overall score (descending)
        scored_responses.sort(key=lambda x: x[1].overall_score, reverse=True)
        
        return scored_responses
    
    def get_score_explanation(self, score: ResponseScore) -> str:
        """Generate human-readable explanation of scores."""
        explanations = []
        
        # Overall score interpretation
        if score.overall_score >= 0.8:
            explanations.append("🟢 Excellent response quality")
        elif score.overall_score >= 0.6:
            explanations.append("🟡 Good response quality")
        elif score.overall_score >= 0.4:
            explanations.append("🟠 Fair response quality")
        else:
            explanations.append("🔴 Poor response quality")
        
        # Individual score explanations
        if score.relevance_score >= 0.7:
            explanations.append("✅ Highly relevant to the question")
        elif score.relevance_score >= 0.4:
            explanations.append("⚠️ Moderately relevant")
        else:
            explanations.append("❌ Low relevance to question")
        
        if score.coherence_score >= 0.7:
            explanations.append("✅ Well-structured and coherent")
        elif score.coherence_score >= 0.4:
            explanations.append("⚠️ Somewhat coherent")
        else:
            explanations.append("❌ Poor structure and flow")
        
        if score.completeness_score >= 0.7:
            explanations.append("✅ Comprehensive answer")
        elif score.completeness_score >= 0.4:
            explanations.append("⚠️ Partially complete")
        else:
            explanations.append("❌ Incomplete answer")
        
        if score.confidence_score >= 0.7:
            explanations.append("✅ High confidence in sources")
        elif score.confidence_score >= 0.4:
            explanations.append("⚠️ Moderate confidence")
        else:
            explanations.append("❌ Low confidence in sources")
        
        return "\n".join(explanations)
