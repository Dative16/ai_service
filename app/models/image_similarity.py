"""
Image Similarity Model using CLIP for product verification
Handles: Product authenticity check, delivery verification, visual similarity matching
"""

import torch
import clip
import numpy as np
from PIL import Image
import io
import logging
from typing import List, Dict, Tuple, Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor
import requests
from pathlib import Path

logger = logging.getLogger(__name__)

class ImageSimilarityModel:
    def __init__(self, model_name: str = "ViT-B/32", device: Optional[str] = None):
        """
        Initialize CLIP model for image similarity
        
        Args:
            model_name: CLIP model variant ('ViT-B/32', 'ViT-B/16', 'RN50', etc.)
            device: Device to run model on ('cuda', 'cpu', or None for auto-detect)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.model = None
        self.preprocess = None
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        self._load_model()
        logger.info(f"ImageSimilarityModel initialized on {self.device}")
    
    def _load_model(self):
        """Load CLIP model and preprocessing pipeline"""
        try:
            self.model, self.preprocess = clip.load(self.model_name, device=self.device)
            self.model.eval()
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            raise
    
    async def encode_image(self, image_input) -> np.ndarray:
        """
        Encode single image to vector embedding
        
        Args:
            image_input: PIL Image, numpy array, or file path
            
        Returns:
            numpy array: Image embedding vector
        """
        def _encode():
            try:
                # Handle different input types
                if isinstance(image_input, str):
                    image = Image.open(image_input).convert('RGB')
                elif isinstance(image_input, np.ndarray):
                    image = Image.fromarray(image_input).convert('RGB')
                elif hasattr(image_input, 'read'):  # File-like object
                    image_input.seek(0)
                    image = Image.open(image_input).convert('RGB')
                else:
                    image = image_input.convert('RGB')
                
                # Preprocess and encode
                image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    image_features = self.model.encode_image(image_tensor)
                    # Normalize embeddings
                    image_features = image_features / image_features.norm(dim=1, keepdim=True)
                
                return image_features.cpu().numpy().flatten()
                
            except Exception as e:
                logger.error(f"Error encoding image: {e}")
                raise
        
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _encode)
    
    async def encode_batch(self, images: List) -> np.ndarray:
        """
        Encode multiple images efficiently
        
        Args:
            images: List of image inputs
            
        Returns:
            numpy array: Batch of image embeddings
        """
        def _encode_batch():
            try:
                processed_images = []
                
                for img_input in images:
                    if isinstance(img_input, str):
                        image = Image.open(img_input).convert('RGB')
                    elif isinstance(img_input, np.ndarray):
                        image = Image.fromarray(img_input).convert('RGB')
                    else:
                        image = img_input.convert('RGB')
                    
                    processed_images.append(self.preprocess(image))
                
                # Stack into batch tensor
                batch_tensor = torch.stack(processed_images).to(self.device)
                
                with torch.no_grad():
                    batch_features = self.model.encode_image(batch_tensor)
                    # Normalize embeddings
                    batch_features = batch_features / batch_features.norm(dim=1, keepdim=True)
                
                return batch_features.cpu().numpy()
                
            except Exception as e:
                logger.error(f"Error encoding image batch: {e}")
                raise
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _encode_batch)
    
    async def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First image embedding
            embedding2: Second image embedding
            
        Returns:
            float: Similarity score (0-1)
        """
        def _calculate():
            # Normalize embeddings if not already normalized
            norm1 = embedding1 / np.linalg.norm(embedding1)
            norm2 = embedding2 / np.linalg.norm(embedding2)
            
            # Cosine similarity
            similarity = np.dot(norm1, norm2)
            return float(similarity)
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _calculate)
    
    async def find_similar_products(self, query_embedding: np.ndarray, 
                                   product_embeddings: Dict[int, np.ndarray],
                                   top_k: int = 5, 
                                   threshold: float = 0.7) -> List[Dict]:
        """
        Find similar products in database
        
        Args:
            query_embedding: Query image embedding
            product_embeddings: Dict mapping product_id to embeddings
            top_k: Number of top results to return
            threshold: Minimum similarity threshold
            
        Returns:
            List of similar products with scores
        """
        def _find_similar():
            similarities = []
            
            for product_id, embedding in product_embeddings.items():
                similarity = np.dot(query_embedding, embedding)
                
                if similarity >= threshold:
                    similarities.append({
                        'product_id': product_id,
                        'similarity_score': float(similarity),
                        'confidence': 'high' if similarity > 0.85 else 'medium' if similarity > 0.75 else 'low'
                    })
            
            # Sort by similarity score
            similarities.sort(key=lambda x: x['similarity_score'], reverse=True)
            return similarities[:top_k]
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _find_similar)
    
    async def verify_product_authenticity(self, product_images: List, 
                                        reference_embeddings: Dict[int, np.ndarray]) -> Dict:
        """
        Verify if product images match known authentic products
        
        Args:
            product_images: List of product images to verify
            reference_embeddings: Database of authentic product embeddings
            
        Returns:
            Dict with verification results
        """
        try:
            # Encode product images
            product_embeddings = await self.encode_batch(product_images)
            
            # Find best matches for each image
            all_matches = []
            for i, embedding in enumerate(product_embeddings):
                matches = await self.find_similar_products(
                    embedding, reference_embeddings, top_k=3, threshold=0.65
                )
                all_matches.append({
                    'image_index': i,
                    'matches': matches
                })
            
            # Aggregate results
            if not all_matches or not any(match['matches'] for match in all_matches):
                return {
                    'verified': False,
                    'confidence_score': 0.0,
                    'status': 'no_reference_found',
                    'message': 'No similar authentic products found',
                    'matches': []
                }
            
            # Calculate overall confidence
            best_scores = [
                max([m['similarity_score'] for m in match['matches']], default=0.0)
                for match in all_matches if match['matches']
            ]
            
            overall_confidence = np.mean(best_scores) if best_scores else 0.0
            
            # Determine verification status
            if overall_confidence >= 0.8:
                status = 'verified'
                verified = True
            elif overall_confidence >= 0.65:
                status = 'needs_review'
                verified = False
            else:
                status = 'suspicious'
                verified = False
            
            return {
                'verified': verified,
                'confidence_score': float(overall_confidence),
                'status': status,
                'message': f'Product authenticity: {status}',
                'matches': all_matches,
                'recommendation': self._get_recommendation(overall_confidence)
            }
            
        except Exception as e:
            logger.error(f"Product authenticity verification failed: {e}")
            return {
                'verified': False,
                'confidence_score': 0.0,
                'status': 'error',
                'message': f'Verification failed: {str(e)}',
                'matches': []
            }
    
    async def verify_delivery(self, delivery_images: List, 
                            original_images: List) -> Dict:
        """
        Verify delivered product matches original listing
        
        Args:
            delivery_images: Images of delivered product
            original_images: Images from original product listing
            
        Returns:
            Dict with delivery verification results
        """
        try:
            # Encode both sets of images
            delivery_embeddings = await self.encode_batch(delivery_images)
            original_embeddings = await self.encode_batch(original_images)
            
            # Compare each delivery image with original images
            comparison_scores = []
            
            for i, delivery_emb in enumerate(delivery_embeddings):
                image_scores = []
                
                for j, original_emb in enumerate(original_embeddings):
                    similarity = await self.calculate_similarity(delivery_emb, original_emb)
                    image_scores.append({
                        'delivery_img': i,
                        'original_img': j,
                        'similarity': similarity
                    })
                
                # Get best match for this delivery image
                best_match = max(image_scores, key=lambda x: x['similarity'])
                comparison_scores.append(best_match)
            
            # Calculate overall delivery score
            delivery_score = np.mean([score['similarity'] for score in comparison_scores])
            
            # Determine if delivery is verified
            if delivery_score >= 0.85:
                status = 'verified'
                verified = True
                action = 'release_payment'
            elif delivery_score >= 0.7:
                status = 'likely_match'
                verified = True
                action = 'release_payment'
            elif delivery_score >= 0.5:
                status = 'needs_review'
                verified = False
                action = 'manual_review'
            else:
                status = 'mismatch'
                verified = False
                action = 'create_dispute'
            
            return {
                'delivery_verified': verified,
                'similarity_score': float(delivery_score),
                'status': status,
                'recommended_action': action,
                'detailed_comparisons': comparison_scores,
                'message': self._get_delivery_message(delivery_score)
            }
            
        except Exception as e:
            logger.error(f"Delivery verification failed: {e}")
            return {
                'delivery_verified': False,
                'similarity_score': 0.0,
                'status': 'error',
                'recommended_action': 'manual_review',
                'message': f'Verification failed: {str(e)}'
            }
    
    def _get_recommendation(self, confidence_score: float) -> str:
        """Get recommendation based on confidence score"""
        if confidence_score >= 0.8:
            return "Product appears authentic, approve listing"
        elif confidence_score >= 0.65:
            return "Product needs manual review by moderator"
        else:
            return "Product appears suspicious, request more information"
    
    def _get_delivery_message(self, similarity_score: float) -> str:
        """Get delivery verification message"""
        if similarity_score >= 0.85:
            return "Delivered product matches listing perfectly"
        elif similarity_score >= 0.7:
            return "Delivered product matches listing with minor variations"
        elif similarity_score >= 0.5:
            return "Delivered product has some differences, manual review recommended"
        else:
            return "Delivered product appears significantly different from listing"
    
    async def cleanup(self):
        """Clean up resources"""
        self.executor.shutdown(wait=True)

# Example usage and testing
if __name__ == "__main__":
    async def test_similarity_model():
        model = ImageSimilarityModel()
        
        # Test with sample images (replace with actual image paths)
        try:
            # Test single image encoding
            # embedding = await model.encode_image("sample_product.jpg")
            # print(f"Embedding shape: {embedding.shape}")
            
            # Test similarity calculation
            # similarity = await model.calculate_similarity(embedding1, embedding2)
            # print(f"Similarity score: {similarity}")
            
            print("Image similarity model ready for use")
            
        except Exception as e:
            print(f"Test failed: {e}")
        
        await model.cleanup()
    
    # asyncio.run(test_similarity_model())