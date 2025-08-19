"""
Text Analysis Model using BERT for reviews, descriptions, and sentiment analysis
Handles: Review authenticity, sentiment analysis, text-image consistency
"""

import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, pipeline
import numpy as np
from typing import List, Dict, Optional, Tuple
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import re
from datetime import datetime
import statistics

logger = logging.getLogger(__name__)

class TextAnalysisModel:
    def __init__(self, device: Optional[str] = None):
        """
        Initialize BERT-based models for text analysis
        
        Args:
            device: Device to run models on ('cuda', 'cpu', or None for auto-detect)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Initialize models
        self.sentence_model = None
        self.sentiment_analyzer = None
        self.tokenizer = None
        
        self._load_models()
        logger.info(f"TextAnalysisModel initialized on {self.device}")
    
    def _load_models(self):
        """Load BERT models for different tasks"""
        try:
            # Sentence transformer for embeddings
            from sentence_transformers import SentenceTransformer
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
            
            # Sentiment analysis pipeline
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis", 
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                device=0 if self.device == "cuda" else -1
            )
            
            # Tokenizer for text preprocessing
            self.tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
            
        except Exception as e:
            logger.error(f"Failed to load text analysis models: {e}")
            raise
    
    async def encode_text(self, text: str) -> np.ndarray:
        """
        Encode text to vector embedding
        
        Args:
            text: Input text to encode
            
        Returns:
            numpy array: Text embedding vector
        """
        def _encode():
            try:
                # Clean and preprocess text
                cleaned_text = self._preprocess_text(text)
                
                # Generate embedding
                embedding = self.sentence_model.encode([cleaned_text])
                return embedding[0]
                
            except Exception as e:
                logger.error(f"Error encoding text: {e}")
                raise
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _encode)
    
    async def analyze_sentiment(self, text: str) -> Dict:
        """
        Analyze sentiment of text
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dict with sentiment analysis results
        """
        def _analyze():
            try:
                # Clean text
                cleaned_text = self._preprocess_text(text)
                
                # Analyze sentiment
                result = self.sentiment_analyzer(cleaned_text)
                
                # Map labels to consistent format
                label_mapping = {
                    'LABEL_0': 'negative',
                    'LABEL_1': 'neutral', 
                    'LABEL_2': 'positive',
                    'NEGATIVE': 'negative',
                    'NEUTRAL': 'neutral',
                    'POSITIVE': 'positive'
                }
                
                sentiment = label_mapping.get(result[0]['label'].upper(), result[0]['label'].lower())
                confidence = result[0]['score']
                
                return {
                    'sentiment': sentiment,
                    'confidence': float(confidence),
                    'score': self._sentiment_to_score(sentiment, confidence)
                }
                
            except Exception as e:
                logger.error(f"Error analyzing sentiment: {e}")
                return {
                    'sentiment': 'neutral',
                    'confidence': 0.0,
                    'score': 0.5
                }
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _analyze)
    
    async def analyze_review_authenticity(self, review: str, 
                                        product_title: str = "",
                                        user_history: List[str] = None) -> Dict:
        """
        Analyze if a review appears authentic
        
        Args:
            review: Review text to analyze
            product_title: Product title for relevance check
            user_history: Previous reviews by same user
            
        Returns:
            Dict with authenticity analysis
        """
        try:
            # Basic text quality checks
            quality_score = await self._check_text_quality(review)
            
            # Sentiment analysis
            sentiment_result = await self.analyze_sentiment(review)
            
            # Relevance to product (if product title provided)
            relevance_score = 1.0
            if product_title:
                relevance_score = await self._check_relevance(review, product_title)
            
            # Check for spam patterns
            spam_score = await self._detect_spam_patterns(review)
            
            # User consistency check (if history provided)
            consistency_score = 1.0
            if user_history:
                consistency_score = await self._check_user_consistency(review, user_history)
            
            # Calculate overall authenticity score
            weights = {
                'quality': 0.3,
                'relevance': 0.25,
                'spam': 0.25,
                'consistency': 0.2
            }
            
            authenticity_score = (
                quality_score * weights['quality'] +
                relevance_score * weights['relevance'] +
                (1 - spam_score) * weights['spam'] +  # Invert spam score
                consistency_score * weights['consistency']
            )
            
            # Determine authenticity status
            if authenticity_score >= 0.8:
                status = 'authentic'
                action = 'approve'
            elif authenticity_score >= 0.6:
                status = 'likely_authentic'
                action = 'approve'
            elif authenticity_score >= 0.4:
                status = 'suspicious'
                action = 'review'
            else:
                status = 'likely_fake'
                action = 'reject'
            
            return {
                'authentic': authenticity_score >= 0.6,
                'authenticity_score': float(authenticity_score),
                'status': status,
                'recommended_action': action,
                'details': {
                    'quality_score': float(quality_score),
                    'relevance_score': float(relevance_score),
                    'spam_score': float(spam_score),
                    'consistency_score': float(consistency_score),
                    'sentiment': sentiment_result
                },
                'reasons': self._get_authenticity_reasons(
                    quality_score, relevance_score, spam_score, consistency_score
                )
            }
            
        except Exception as e:
            logger.error(f"Review authenticity analysis failed: {e}")
            return {
                'authentic': True,  # Default to authentic on error
                'authenticity_score': 0.5,
                'status': 'error',
                'recommended_action': 'review'
            }
    
    async def check_text_image_consistency(self, description: str, 
                                         image_features: List[str]) -> float:
        """
        Check if product description matches image features
        
        Args:
            description: Product description text
            image_features: List of features extracted from images
            
        Returns:
            float: Consistency score (0-1)
        """
        def _check_consistency():
            try:
                # Extract keywords from description
                desc_keywords = self._extract_keywords(description)
                
                # Calculate overlap with image features
                if not image_features or not desc_keywords:
                    return 0.5  # Neutral score if no data
                
                # Simple overlap calculation (can be enhanced with semantic similarity)
                matches = 0
                total_features = len(image_features)
                
                for feature in image_features:
                    feature_lower = feature.lower()
                    for keyword in desc_keywords:
                        if keyword in feature_lower or feature_lower in keyword:
                            matches += 1
                            break
                
                consistency_score = matches / total_features if total_features > 0 else 0.0
                
                # Boost score if description is detailed and relevant
                if len(desc_keywords) >= 3 and consistency_score > 0.3:
                    consistency_score = min(1.0, consistency_score * 1.2)
                
                return consistency_score
                
            except Exception as e:
                logger.error(f"Error checking text-image consistency: {e}")
                return 0.5
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _check_consistency)
    
    async def aggregate_review_insights(self, reviews: List[Dict]) -> Dict:
        """
        Aggregate insights from multiple reviews
        
        Args:
            reviews: List of review dictionaries with 'text', 'rating', 'date'
            
        Returns:
            Dict with aggregated insights
        """
        try:
            if not reviews:
                return {
                    'overall_sentiment': 'neutral',
                    'average_rating': 0.0,
                    'authenticity_rate': 1.0,
                    'total_reviews': 0,
                    'insights': []
                }
            
            # Analyze each review
            analysis_tasks = []
            for review in reviews:
                task = self.analyze_review_authenticity(review.get('text', ''))
                analysis_tasks.append(task)
            
            analyses = await asyncio.gather(*analysis_tasks)
            
            # Calculate aggregates
            sentiments = []
            authenticity_scores = []
            ratings = []
            
            for i, analysis in enumerate(analyses):
                sentiments.append(analysis['details']['sentiment']['score'])
                authenticity_scores.append(analysis['authenticity_score'])
                if 'rating' in reviews[i]:
                    ratings.append(reviews[i]['rating'])
            
            # Overall sentiment
            avg_sentiment_score = np.mean(sentiments) if sentiments else 0.5
            overall_sentiment = 'positive' if avg_sentiment_score > 0.6 else 'negative' if avg_sentiment_score < 0.4 else 'neutral'
            
            # Authenticity rate
            authentic_reviews = sum(1 for score in authenticity_scores if score >= 0.6)
            authenticity_rate = authentic_reviews / len(authenticity_scores)
            
            # Average rating
            average_rating = np.mean(ratings) if ratings else 0.0
            
            return {
                'overall_sentiment': overall_sentiment,
                'sentiment_score': float(avg_sentiment_score),
                'average_rating': float(average_rating),
                'authenticity_rate': float(authenticity_rate),
                'total_reviews': len(reviews),
                'authentic_reviews': authentic_reviews,
                'insights': self._generate_insights(sentiments, authenticity_scores, ratings),
                'recommendation': self._get_product_recommendation(
                    avg_sentiment_score, authenticity_rate, average_rating
                )
            }
            
        except Exception as e:
            logger.error(f"Review aggregation failed: {e}")
            return {
                'overall_sentiment': 'neutral',
                'average_rating': 0.0,
                'authenticity_rate': 1.0,
                'total_reviews': len(reviews),
                'insights': []
            }
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove excessive punctuation
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        
        return text
    
    def _sentiment_to_score(self, sentiment: str, confidence: float) -> float:
        """Convert sentiment to numerical score"""
        sentiment_scores = {
            'positive': 0.8,
            'neutral': 0.5,
            'negative': 0.2
        }
        base_score = sentiment_scores.get(sentiment, 0.5)
        
        # Adjust based on confidence
        if confidence > 0.8:
            return base_score
        else:
            # Move towards neutral if low confidence
            return base_score * confidence + 0.5 * (1 - confidence)
    
    async def _check_text_quality(self, text: str) -> float:
        """Check text quality (length, grammar, etc.)"""
        if not text:
            return 0.0
        
        quality_score = 0.0
        
        # Length check (not too short, not too long)
        text_length = len(text.split())
        if 5 <= text_length <= 200:
            quality_score += 0.3
        elif text_length > 200:
            quality_score += 0.2
        
        # Character variety
        unique_chars = len(set(text.lower()))
        if unique_chars > 10:
            quality_score += 0.2
        
        # Sentence structure
        sentences = text.split('.')
        if len(sentences) >= 2:
            quality_score += 0.2
        
        # Capitalization (proper use)
        if text[0].isupper() if text else False:
            quality_score += 0.1
        
        # Contains actual words (not just punctuation/numbers)
        word_chars = sum(1 for c in text if c.isalpha())
        if word_chars / len(text) > 0.7:
            quality_score += 0.2
        
        return min(1.0, quality_score)
    
    async def _check_relevance(self, review: str, product_title: str) -> float:
        """Check if review is relevant to product"""
        try:
            # Encode both texts
            review_emb = await self.encode_text(review)
            title_emb = await self.encode_text(product_title)
            
            # Calculate similarity
            similarity = np.dot(review_emb, title_emb) / (
                np.linalg.norm(review_emb) * np.linalg.norm(title_emb)
            )
            
            return float(max(0.0, similarity))
            
        except Exception:
            return 0.5  # Neutral if can't calculate
    
    async def _detect_spam_patterns(self, text: str) -> float:
        """Detect spam patterns in text"""
        spam_score = 0.0
        text_lower = text.lower()
        
        # Common spam indicators
        spam_patterns = [
            r'click here',
            r'buy now',
            r'limited time',
            r'100% guaranteed',
            r'amazing deal',
            r'www\.',
            r'\.com',
            r'free shipping',
            r'discount code'
        ]
        
        for pattern in spam_patterns:
            if re.search(pattern, text_lower):
                spam_score += 0.2
        
        # Excessive capitalization
        caps_ratio = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        if caps_ratio > 0.3:
            spam_score += 0.3
        
        # Excessive punctuation
        punct_ratio = sum(1 for c in text if c in '!?') / len(text) if text else 0
        if punct_ratio > 0.1:
            spam_score += 0.2
        
        return min(1.0, spam_score)
    
    async def _check_user_consistency(self, review: str, user_history: List[str]) -> float:
        """Check consistency with user's review history"""
        try:
            if not user_history:
                return 1.0
            
            # Encode current review
            current_emb = await self.encode_text(review)
            
            # Encode history and calculate similarities
            similarities = []
            for prev_review in user_history[-5:]:  # Check last 5 reviews
                prev_emb = await self.encode_text(prev_review)
                similarity = np.dot(current_emb, prev_emb) / (
                    np.linalg.norm(current_emb) * np.linalg.norm(prev_emb)
                )
                similarities.append(similarity)
            
            # If all reviews are too similar, it's suspicious
            avg_similarity = np.mean(similarities)
            if avg_similarity > 0.95:
                return 0.2  # Very suspicious
            elif avg_similarity > 0.85:
                return 0.5  # Somewhat suspicious
            else:
                return 1.0  # Normal variation
                
        except Exception:
            return 1.0  # Default to consistent if can't calculate
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from text"""
        # Simple keyword extraction (can be enhanced with NLP libraries)
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        
        # Remove common stop words
        stop_words = {
            'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'this', 'that', 'these', 'those', 'is', 'are', 'was', 'were',
            'will', 'would', 'could', 'should', 'have', 'has', 'had', 'can', 'may'
        }
        
        keywords = [word for word in words if word not in stop_words]
        
        # Return unique keywords
        return list(set(keywords))
    
    def _get_authenticity_reasons(self, quality_score: float, relevance_score: float, 
                                spam_score: float, consistency_score: float) -> List[str]:
        """Generate reasons for authenticity assessment"""
        reasons = []
        
        if quality_score < 0.5:
            reasons.append("Poor text quality (too short, unclear, or poorly structured)")
        
        if relevance_score < 0.5:
            reasons.append("Review content not relevant to the product")
        
        if spam_score > 0.5:
            reasons.append("Contains spam-like patterns or promotional language")
        
        if consistency_score < 0.5:
            reasons.append("Inconsistent with user's previous review patterns")
        
        if not reasons:
            reasons.append("Review appears authentic based on all criteria")
        
        return reasons
    
    def _generate_insights(self, sentiments: List[float], authenticity_scores: List[float], 
                          ratings: List[float]) -> List[str]:
        """Generate insights from review analysis"""
        insights = []
        
        if sentiments:
            avg_sentiment = np.mean(sentiments)
            if avg_sentiment > 0.7:
                insights.append("Customers are very satisfied with this product")
            elif avg_sentiment < 0.3:
                insights.append("Customers express significant dissatisfaction")
        
        if authenticity_scores:
            auth_rate = sum(1 for s in authenticity_scores if s >= 0.6) / len(authenticity_scores)
            if auth_rate < 0.7:
                insights.append("High percentage of potentially fake reviews detected")
            elif auth_rate > 0.9:
                insights.append("Reviews appear highly authentic")
        
        if ratings:
            rating_variance = np.var(ratings)
            if rating_variance < 0.5:
                insights.append("Ratings are suspiciously uniform")
            elif rating_variance > 2.0:
                insights.append("Mixed ratings suggest varied customer experiences")
        
        return insights
    
    def _get_product_recommendation(self, sentiment_score: float, 
                                   authenticity_rate: float, 
                                   average_rating: float) -> str:
        """Get overall product recommendation"""
        # Weight the factors
        overall_score = (
            sentiment_score * 0.4 + 
            authenticity_rate * 0.4 + 
            (average_rating / 5.0) * 0.2
        )
        
        if overall_score > 0.8:
            return "Highly recommended - authentic positive reviews"
        elif overall_score > 0.6:
            return "Recommended - generally positive feedback"
        elif overall_score > 0.4:
            return "Consider carefully - mixed or questionable reviews"
        else:
            return "Not recommended - poor reviews or low authenticity"
    
    async def cleanup(self):
        """Clean up resources"""
        self.executor.shutdown(wait=True)

# Example usage and testing
if __name__ == "__main__":
    async def test_text_analysis():
        model = TextAnalysisModel()
        
        # Test sentiment analysis
        test_review = "This product is amazing! Great quality and fast shipping. Highly recommend!"
        sentiment = await model.analyze_sentiment(test_review)
        print(f"Sentiment: {sentiment}")
        
        # Test review authenticity
        authenticity = await model.analyze_review_authenticity(test_review, "Smartphone Case")
        print(f"Authenticity: {authenticity}")
        
        await model.cleanup()
    
    # asyncio.run(test_text_analysis())