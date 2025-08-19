"""
Quality Detection Model for product defect detection and quality assessment
Handles: Defect detection, damage assessment, product condition verification
"""

import torch
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Tuple, Optional, Any
import logging
import json
from pathlib import Path

logger = logging.getLogger(__name__)

class QualityDetectionModel:
    def __init__(self, device: Optional[str] = None):
        """
        Initialize quality detection model
        
        Args:
            device: Device to run model on ('cuda', 'cpu', or None for auto-detect)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Model components
        self.quality_model = None
        self.defect_model = None
        self.transform = None
        
        # Quality categories and thresholds
        self.quality_categories = {
            'excellent': 0.9,
            'good': 0.7,
            'fair': 0.5,
            'poor': 0.3,
            'damaged': 0.0
        }
        
        self.defect_types = [
            'scratch', 'crack', 'dent', 'discoloration', 'missing_part', 
            'blur', 'poor_lighting', 'packaging_damage', 'wear', 'stain'
        ]
        
        self._load_models()
        logger.info(f"QualityDetectionModel initialized on {self.device}")
    
    def _load_models(self):
        """Load pre-trained models for quality detection"""
        try:
            # Load EfficientNet for general quality assessment
            self.quality_model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            
            # Modify final layer for quality classification
            num_features = self.quality_model.classifier[1].in_features
            self.quality_model.classifier[1] = nn.Linear(num_features, len(self.quality_categories))
            
            self.quality_model.to(self.device)
            self.quality_model.eval()
            
            # Image preprocessing pipeline
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
        except Exception as e:
            logger.error(f"Failed to load quality detection models: {e}")
            raise
    
    async def assess_image_quality(self, image_input) -> Dict:
        """
        Assess overall image and product quality
        
        Args:
            image_input: PIL Image, numpy array, or file path
            
        Returns:
            Dict with quality assessment results
        """
        def _assess_quality():
            try:
                # Prepare image
                image = self._prepare_image(image_input)
                if image is None:
                    return self._error_result("Invalid image input")
                
                # Technical quality checks
                technical_quality = self._check_technical_quality(image)
                
                # Visual quality assessment using AI
                ai_quality = self._assess_ai_quality(image)
                
                # Defect detection
                defects = self._detect_defects(image)
                
                # Calculate overall quality score
                overall_score = self._calculate_overall_quality(
                    technical_quality, ai_quality, defects
                )
                
                # Determine quality category
                quality_category = self._get_quality_category(overall_score)
                
                return {
                    'quality_score': float(overall_score),
                    'quality_category': quality_category,
                    'technical_quality': technical_quality,
                    'ai_quality': ai_quality,
                    'defects_detected': defects,
                    'recommendations': self._get_quality_recommendations(
                        overall_score, technical_quality, defects
                    ),
                    'suitable_for_sale': overall_score >= 0.5,
                    'confidence': self._calculate_confidence(technical_quality, ai_quality)
                }
                
            except Exception as e:
                logger.error(f"Quality assessment failed: {e}")
                return self._error_result(f"Assessment failed: {str(e)}")
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _assess_quality)
    
    async def detect_specific_defects(self, image_input, 
                                    defect_types: List[str] = None) -> Dict:
        """
        Detect specific types of defects in product images
        
        Args:
            image_input: PIL Image, numpy array, or file path
            defect_types: List of specific defects to look for
            
        Returns:
            Dict with defect detection results
        """
        def _detect_defects():
            try:
                image = self._prepare_image(image_input)
                if image is None:
                    return self._error_result("Invalid image input")
                
                # Convert to numpy for OpenCV processing
                img_array = np.array(image)
                
                # Detect each type of defect
                detected_defects = {}
                defect_list = defect_types or self.defect_types
                
                for defect_type in defect_list:
                    detection_result = self._detect_single_defect(img_array, defect_type)
                    if detection_result['detected']:
                        detected_defects[defect_type] = detection_result
                
                # Calculate severity
                severity_score = self._calculate_defect_severity(detected_defects)
                
                return {
                    'defects_found': len(detected_defects),
                    'defects': detected_defects,
                    'severity_score': float(severity_score),
                    'severity_level': self._get_severity_level(severity_score),
                    'action_required': severity_score > 0.5,
                    'detailed_analysis': self._get_defect_analysis(detected_defects)
                }
                
            except Exception as e:
                logger.error(f"Defect detection failed: {e}")
                return self._error_result(f"Detection failed: {str(e)}")
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _detect_defects)
    
    async def compare_product_condition(self, original_images: List, 
                                      received_images: List) -> Dict:
        """
        Compare condition of received product vs original listing
        
        Args:
            original_images: Images from product listing
            received_images: Images of received product
            
        Returns:
            Dict with condition comparison results
        """
        try:
            # Assess quality of both sets
            original_assessments = []
            received_assessments = []
            
            for img in original_images:
                assessment = await self.assess_image_quality(img)
                original_assessments.append(assessment)
            
            for img in received_images:
                assessment = await self.assess_image_quality(img)
                received_assessments.append(assessment)
            
            # Calculate average quality scores
            orig_avg_score = np.mean([a['quality_score'] for a in original_assessments])
            recv_avg_score = np.mean([a['quality_score'] for a in received_assessments])
            
            # Compare defects
            orig_defects = set()
            recv_defects = set()
            
            for assessment in original_assessments:
                orig_defects.update(assessment['defects_detected'].keys())
            
            for assessment in received_assessments:
                recv_defects.update(assessment['defects_detected'].keys())
            
            # New defects in received product
            new_defects = recv_defects - orig_defects
            
            # Quality degradation
            quality_change = recv_avg_score - orig_avg_score
            
            # Overall condition match
            condition_match = self._calculate_condition_match(
                orig_avg_score, recv_avg_score, new_defects
            )
            
            return {
                'condition_match': float(condition_match),
                'quality_change': float(quality_change),
                'original_quality': float(orig_avg_score),
                'received_quality': float(recv_avg_score),
                'new_defects': list(new_defects),
                'condition_acceptable': condition_match >= 0.7,
                'quality_degraded': quality_change < -0.1,
                'analysis': self._get_condition_analysis(
                    quality_change, new_defects, condition_match
                ),
                'recommendation': self._get_condition_recommendation(condition_match)
            }
            
        except Exception as e:
            logger.error(f"Condition comparison failed: {e}")
            return self._error_result(f"Comparison failed: {str(e)}")
    
    async def batch_quality_assessment(self, images: List) -> Dict:
        """
        Assess quality of multiple images efficiently
        
        Args:
            images: List of images to assess
            
        Returns:
            Dict with batch assessment results
        """
        try:
            # Process all images
            tasks = [self.assess_image_quality(img) for img in images]
            assessments = await asyncio.gather(*tasks)
            
            # Aggregate results
            quality_scores = [a['quality_score'] for a in assessments if 'quality_score' in a]
            
            if not quality_scores:
                return self._error_result("No valid assessments")
            
            # Calculate statistics
            avg_quality = np.mean(quality_scores)
            min_quality = np.min(quality_scores)
            max_quality = np.max(quality_scores)
            std_quality = np.std(quality_scores)
            
            # Count quality categories
            categories = {}
            for assessment in assessments:
                if 'quality_category' in assessment:
                    cat = assessment['quality_category']
                    categories[cat] = categories.get(cat, 0) + 1
            
            # Overall product quality
            overall_category = self._get_quality_category(avg_quality)
            
            return {
                'total_images': len(images),
                'successful_assessments': len(assessments),
                'average_quality': float(avg_quality),
                'minimum_quality': float(min_quality),
                'maximum_quality': float(max_quality),
                'quality_consistency': float(1.0 - min(1.0, std_quality)),
                'overall_category': overall_category,
                'category_distribution': categories,
                'individual_assessments': assessments,
                'suitable_for_listing': avg_quality >= 0.6 and min_quality >= 0.4
            }
            
        except Exception as e:
            logger.error(f"Batch quality assessment failed: {e}")
            return self._error_result(f"Batch assessment failed: {str(e)}")
    
    def _prepare_image(self, image_input) -> Optional[Image.Image]:
        """Convert various image inputs to PIL Image"""
        try:
            if isinstance(image_input, str):
                return Image.open(image_input).convert('RGB')
            elif isinstance(image_input, np.ndarray):
                return Image.fromarray(image_input).convert('RGB')
            elif hasattr(image_input, 'read'):
                image_input.seek(0)
                return Image.open(image_input).convert('RGB')
            elif isinstance(image_input, Image.Image):
                return image_input.convert('RGB')
            else:
                return None
        except Exception as e:
            logger.error(f"Error preparing image: {e}")
            return None
    
    def _check_technical_quality(self, image: Image.Image) -> Dict:
        """Check technical aspects of image quality"""
        try:
            img_array = np.array(image)
            
            # Resolution check
            height, width = img_array.shape[:2]
            resolution_score = min(1.0, (width * height) / (800 * 600))  # Normalize to 800x600
            
            # Brightness analysis
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            brightness = np.mean(gray) / 255.0
            brightness_score = 1.0 - abs(0.5 - brightness) * 2  # Optimal around 0.5
            
            # Contrast analysis
            contrast = np.std(gray) / 255.0
            contrast_score = min(1.0, contrast * 4)  # Higher contrast is better
            
            # Blur detection using Laplacian variance
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            blur_score = min(1.0, laplacian_var / 100.0)  # Threshold of 100
            
            # Noise analysis
            noise_score = self._calculate_noise_score(gray)
            
            # Calculate overall technical score
            weights = {
                'resolution': 0.2,
                'brightness': 0.2,
                'contrast': 0.2,
                'blur': 0.25,
                'noise': 0.15
            }
            
            technical_score = (
                resolution_score * weights['resolution'] +
                brightness_score * weights['brightness'] +
                contrast_score * weights['contrast'] +
                blur_score * weights['blur'] +
                noise_score * weights['noise']
            )
            
            return {
                'overall_score': float(technical_score),
                'resolution': {
                    'width': width,
                    'height': height,
                    'score': float(resolution_score)
                },
                'brightness': {
                    'level': float(brightness),
                    'score': float(brightness_score)
                },
                'contrast': {
                    'level': float(contrast),
                    'score': float(contrast_score)
                },
                'sharpness': {
                    'laplacian_variance': float(laplacian_var),
                    'score': float(blur_score)
                },
                'noise_level': {
                    'score': float(noise_score)
                }
            }
            
        except Exception as e:
            logger.error(f"Technical quality check failed: {e}")
            return {'overall_score': 0.5}
    
    def _assess_ai_quality(self, image: Image.Image) -> Dict:
        """Use AI model to assess visual quality"""
        try:
            # Preprocess image
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Get AI assessment (placeholder - would need trained model)
            with torch.no_grad():
                # This is a simplified version - in practice, you'd have a trained quality model
                features = self.quality_model.features(image_tensor)
                pooled_features = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
                flattened = torch.flatten(pooled_features, 1)
                
                # Simple quality score based on feature variance (placeholder logic)
                feature_variance = torch.var(flattened, dim=1).item()
                ai_score = min(1.0, feature_variance / 10.0)  # Normalize
            
            return {
                'ai_score': float(ai_score),
                'confidence': 0.8,  # Placeholder confidence
                'features_analyzed': True
            }
            
        except Exception as e:
            logger.error(f"AI quality assessment failed: {e}")
            return {'ai_score': 0.5, 'confidence': 0.0}
    
    def _detect_defects(self, image: Image.Image) -> Dict:
        """Detect various types of defects in the image"""
        img_array = np.array(image)
        detected_defects = {}
        
        try:
            # Scratch detection (using edge detection)
            scratches = self._detect_scratches(img_array)
            if scratches['detected']:
                detected_defects['scratches'] = scratches
            
            # Crack detection
            cracks = self._detect_cracks(img_array)
            if cracks['detected']:
                detected_defects['cracks'] = cracks
            
            # Discoloration detection
            discoloration = self._detect_discoloration(img_array)
            if discoloration['detected']:
                detected_defects['discoloration'] = discoloration
            
            # Poor lighting detection
            lighting = self._detect_poor_lighting(img_array)
            if lighting['detected']:
                detected_defects['poor_lighting'] = lighting
            
        except Exception as e:
            logger.error(f"Defect detection failed: {e}")
        
        return detected_defects
    
    def _detect_single_defect(self, img_array: np.ndarray, defect_type: str) -> Dict:
        """Detect a specific type of defect"""
        detection_methods = {
            'scratch': self._detect_scratches,
            'crack': self._detect_cracks,
            'discoloration': self._detect_discoloration,
            'poor_lighting': self._detect_poor_lighting,
            'blur': self._detect_blur,
            'stain': self._detect_stains
        }
        
        method = detection_methods.get(defect_type)
        if method:
            return method(img_array)
        else:
            return {'detected': False, 'confidence': 0.0}
    
    def _detect_scratches(self, img_array: np.ndarray) -> Dict:
        """Detect scratches using edge detection"""
        try:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            
            # Apply Canny edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Find lines using HoughLinesP
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                                   minLineLength=30, maxLineGap=10)
            
            if lines is not None and len(lines) > 10:  # Many lines might indicate scratches
                return {
                    'detected': True,
                    'confidence': min(1.0, len(lines) / 50.0),
                    'severity': 'medium' if len(lines) < 25 else 'high',
                    'count': len(lines)
                }
            
            return {'detected': False, 'confidence': 0.0}
            
        except Exception:
            return {'detected': False, 'confidence': 0.0}
    
    def _detect_cracks(self, img_array: np.ndarray) -> Dict:
        """Detect cracks using morphological operations"""
        try:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            
            # Enhance thin dark lines (potential cracks)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
            
            # Threshold to get potential crack regions
            _, thresh = cv2.threshold(tophat, 10, 255, cv2.THRESH_BINARY)
            
            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours that look like cracks (long and thin)
            crack_contours = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 20:  # Minimum area
                    rect = cv2.minAreaRect(contour)
                    width, height = rect[1]
                    aspect_ratio = max(width, height) / (min(width, height) + 0.001)
                    
                    if aspect_ratio > 5:  # Long and thin
                        crack_contours.append(contour)
            
            if crack_contours:
                return {
                    'detected': True,
                    'confidence': min(1.0, len(crack_contours) / 5.0),
                    'severity': 'high',
                    'count': len(crack_contours)
                }
            
            return {'detected': False, 'confidence': 0.0}
            
        except Exception:
            return {'detected': False, 'confidence': 0.0}
    
    def _detect_discoloration(self, img_array: np.ndarray) -> Dict:
        """Detect discoloration or uneven color distribution"""
        try:
            # Convert to LAB color space for better color analysis
            lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            
            # Calculate color variance
            l_channel, a_channel, b_channel = cv2.split(lab)
            
            # Calculate standard deviation of color channels
            l_std = np.std(l_channel)
            a_std = np.std(a_channel)
            b_std = np.std(b_channel)
            
            # High variance might indicate discoloration
            color_variance = (l_std + a_std + b_std) / 3.0
            
            if color_variance > 30:  # Threshold for discoloration
                return {
                    'detected': True,
                    'confidence': min(1.0, (color_variance - 30) / 50.0),
                    'severity': 'medium' if color_variance < 50 else 'high',
                    'color_variance': float(color_variance)
                }
            
            return {'detected': False, 'confidence': 0.0}
            
        except Exception:
            return {'detected': False, 'confidence': 0.0}
    
    def _detect_poor_lighting(self, img_array: np.ndarray) -> Dict:
        """Detect poor lighting conditions"""
        try:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            
            # Calculate brightness statistics
            mean_brightness = np.mean(gray)
            brightness_std = np.std(gray)
            
            # Check for underexposure, overexposure, or uneven lighting
            underexposed = mean_brightness < 50
            overexposed = mean_brightness > 200
            uneven_lighting = brightness_std < 20  # Very uniform might indicate poor lighting
            
            if underexposed or overexposed or uneven_lighting:
                issue_type = 'underexposed' if underexposed else 'overexposed' if overexposed else 'uneven'
                
                return {
                    'detected': True,
                    'confidence': 0.8,
                    'issue_type': issue_type,
                    'mean_brightness': float(mean_brightness),
                    'brightness_std': float(brightness_std)
                }
            
            return {'detected': False, 'confidence': 0.0}
            
        except Exception:
            return {'detected': False, 'confidence': 0.0}
    
    def _detect_blur(self, img_array: np.ndarray) -> Dict:
        """Detect image blur"""
        try:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Lower variance indicates more blur
            if laplacian_var < 100:  # Threshold for blur detection
                return {
                    'detected': True,
                    'confidence': min(1.0, (100 - laplacian_var) / 100.0),
                    'severity': 'high' if laplacian_var < 50 else 'medium',
                    'laplacian_variance': float(laplacian_var)
                }
            
            return {'detected': False, 'confidence': 0.0}
            
        except Exception:
            return {'detected': False, 'confidence': 0.0}
    
    def _detect_stains(self, img_array: np.ndarray) -> Dict:
        """Detect stains or spots"""
        try:
            # Convert to different color spaces for stain detection
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            # Look for dark spots that might be stains
            _, saturation, value = cv2.split(hsv)
            
            # Create mask for potential stains (low value, various saturation)
            stain_mask = cv2.inRange(value, 0, 80)
            
            # Find contours of potential stains
            contours, _ = cv2.findContours(stain_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter small contours that might be stains
            stain_contours = [c for c in contours if cv2.contourArea(c) > 50]
            
            if stain_contours:
                return {
                    'detected': True,
                    'confidence': min(1.0, len(stain_contours) / 10.0),
                    'count': len(stain_contours),
                    'severity': 'medium'
                }
            
            return {'detected': False, 'confidence': 0.0}
            
        except Exception:
            return {'detected': False, 'confidence': 0.0}
    
    def _calculate_noise_score(self, gray_image: np.ndarray) -> float:
        """Calculate noise level in image"""
        try:
            # Apply Gaussian blur and calculate difference
            blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
            noise = cv2.absdiff(gray_image, blurred)
            
            # Calculate noise level
            noise_level = np.mean(noise) / 255.0
            
            # Convert to quality score (lower noise = higher score)
            noise_score = 1.0 - min(1.0, noise_level * 10)
            
            return noise_score
            
        except Exception:
            return 0.5  # Default score if calculation fails
    
    def _calculate_overall_quality(self, technical_quality: Dict, 
                                 ai_quality: Dict, defects: Dict) -> float:
        """Calculate overall quality score"""
        # Extract scores
        tech_score = technical_quality.get('overall_score', 0.5)
        ai_score = ai_quality.get('ai_score', 0.5)
        
        # Calculate defect penalty
        defect_penalty = len(defects) * 0.1  # Each defect reduces score by 0.1
        
        # Weighted combination
        weights = {
            'technical': 0.4,
            'ai': 0.4,
            'defects': 0.2
        }
        
        overall_score = (
            tech_score * weights['technical'] +
            ai_score * weights['ai'] +
            max(0.0, (1.0 - defect_penalty)) * weights['defects']
        )
        
        return max(0.0, min(1.0, overall_score))
    
    def _get_quality_category(self, score: float) -> str:
        """Get quality category from score"""
        for category, threshold in sorted(self.quality_categories.items(), 
                                        key=lambda x: x[1], reverse=True):
            if score >= threshold:
                return category
        return 'damaged'
    
    def _get_quality_recommendations(self, overall_score: float, 
                                   technical_quality: Dict, defects: Dict) -> List[str]:
        """Generate recommendations for improving quality"""
        recommendations = []
        
        if overall_score < 0.6:
            recommendations.append("Image quality needs improvement for listing")
        
        tech_score = technical_quality.get('overall_score', 1.0)
        if tech_score < 0.6:
            brightness = technical_quality.get('brightness', {})
            if brightness.get('score', 1.0) < 0.5:
                recommendations.append("Improve lighting conditions")
            
            sharpness = technical_quality.get('sharpness', {})
            if sharpness.get('score', 1.0) < 0.5:
                recommendations.append("Take sharper, less blurry photos")
            
            resolution = technical_quality.get('resolution', {})
            if resolution.get('score', 1.0) < 0.5:
                recommendations.append("Use higher resolution camera")
        
        if defects:
            recommendations.append("Address visible defects before listing")
            for defect_type in defects:
                if defect_type == 'poor_lighting':
                    recommendations.append("Retake photos with better lighting")
                elif defect_type in ['scratches', 'cracks']:
                    recommendations.append("Consider repair or mention defects in description")
        
        if overall_score >= 0.8:
            recommendations.append("Excellent quality - ready for premium listing")
        
        return recommendations
    
    def _calculate_confidence(self, technical_quality: Dict, ai_quality: Dict) -> float:
        """Calculate confidence in quality assessment"""
        tech_confidence = 0.8  # Technical analysis is quite reliable
        ai_confidence = ai_quality.get('confidence', 0.5)
        
        # Average confidence weighted by method reliability
        overall_confidence = (tech_confidence * 0.6 + ai_confidence * 0.4)
        
        return overall_confidence
    
    def _calculate_defect_severity(self, defects: Dict) -> float:
        """Calculate overall severity of detected defects"""
        if not defects:
            return 0.0
        
        severity_weights = {
            'low': 0.2,
            'medium': 0.5,
            'high': 0.8
        }
        
        total_severity = 0.0
        for defect_info in defects.values():
            severity = defect_info.get('severity', 'medium')
            confidence = defect_info.get('confidence', 0.5)
            
            defect_severity = severity_weights.get(severity, 0.5) * confidence
            total_severity += defect_severity
        
        # Normalize by number of defects and cap at 1.0
        average_severity = total_severity / len(defects)
        return min(1.0, average_severity)
    
    def _get_severity_level(self, severity_score: float) -> str:
        """Get severity level from score"""
        if severity_score >= 0.7:
            return 'high'
        elif severity_score >= 0.4:
            return 'medium'
        elif severity_score >= 0.1:
            return 'low'
        else:
            return 'none'
    
    def _get_defect_analysis(self, defects: Dict) -> List[str]:
        """Generate detailed defect analysis"""
        analysis = []
        
        if not defects:
            analysis.append("No significant defects detected")
            return analysis
        
        for defect_type, info in defects.items():
            severity = info.get('severity', 'unknown')
            confidence = info.get('confidence', 0.0)
            
            if confidence > 0.7:
                certainty = "high confidence"
            elif confidence > 0.4:
                certainty = "moderate confidence"
            else:
                certainty = "low confidence"
            
            analysis.append(f"{defect_type.title()}: {severity} severity ({certainty})")
        
        return analysis
    
    def _calculate_condition_match(self, orig_score: float, recv_score: float, 
                                 new_defects: set) -> float:
        """Calculate how well received product matches original condition"""
        # Base score from quality comparison
        quality_match = 1.0 - abs(orig_score - recv_score)
        
        # Penalty for new defects
        defect_penalty = len(new_defects) * 0.15  # Each new defect reduces by 15%
        
        # Calculate overall condition match
        condition_match = max(0.0, quality_match - defect_penalty)
        
        return condition_match
    
    def _get_condition_analysis(self, quality_change: float, 
                              new_defects: set, condition_match: float) -> str:
        """Generate condition analysis text"""
        if condition_match >= 0.9:
            return "Product condition matches listing perfectly"
        elif condition_match >= 0.7:
            return "Product condition closely matches listing with minor differences"
        elif condition_match >= 0.5:
            return "Product condition somewhat different from listing"
        elif quality_change < -0.2:
            return "Product appears significantly damaged compared to listing"
        elif new_defects:
            defect_list = ", ".join(new_defects)
            return f"Product has new defects not shown in listing: {defect_list}"
        else:
            return "Product condition does not match listing"
    
    def _get_condition_recommendation(self, condition_match: float) -> str:
        """Get recommendation based on condition match"""
        if condition_match >= 0.8:
            return "ACCEPT_DELIVERY"
        elif condition_match >= 0.6:
            return "REQUEST_SELLER_EXPLANATION" 
        elif condition_match >= 0.4:
            return "CONSIDER_PARTIAL_REFUND"
        else:
            return "REQUEST_FULL_REFUND"
    
    def _error_result(self, message: str) -> Dict:
        """Return standardized error result"""
        return {
            'error': True,
            'message': message,
            'quality_score': 0.0,
            'quality_category': 'unknown',
            'suitable_for_sale': False
        }
    
    async def cleanup(self):
        """Clean up resources"""
        self.executor.shutdown(wait=True)

# Utility functions for integration
class ProductQualityAnalyzer:
    """High-level analyzer combining all quality detection features"""
    
    def __init__(self):
        self.quality_model = QualityDetectionModel()
        self.analysis_cache = {}
    
    async def analyze_product_listing(self, product_images: List, 
                                    product_info: Dict = None) -> Dict:
        """
        Complete analysis for product listing
        
        Args:
            product_images: List of product images
            product_info: Optional product information
            
        Returns:
            Dict with complete analysis
        """
        try:
            # Batch quality assessment
            quality_analysis = await self.quality_model.batch_quality_assessment(product_images)
            
            # Individual defect detection for worst quality images
            detailed_defects = {}
            if quality_analysis.get('individual_assessments'):
                worst_images = sorted(
                    enumerate(quality_analysis['individual_assessments']),
                    key=lambda x: x[1].get('quality_score', 0.0)
                )[:2]  # Analyze 2 worst images in detail
                
                for idx, assessment in worst_images:
                    if assessment.get('quality_score', 1.0) < 0.7:
                        defect_analysis = await self.quality_model.detect_specific_defects(
                            product_images[idx]
                        )
                        detailed_defects[f'image_{idx}'] = defect_analysis
            
            # Generate listing recommendations
            listing_ready = (
                quality_analysis.get('suitable_for_listing', False) and
                quality_analysis.get('average_quality', 0.0) >= 0.6
            )
            
            recommendations = self._generate_listing_recommendations(
                quality_analysis, detailed_defects
            )
            
            return {
                'listing_ready': listing_ready,
                'overall_quality': quality_analysis.get('average_quality', 0.0),
                'quality_analysis': quality_analysis,
                'detailed_defects': detailed_defects,
                'recommendations': recommendations,
                'trust_score_impact': self._calculate_trust_impact(quality_analysis),
                'estimated_buyer_satisfaction': self._estimate_buyer_satisfaction(quality_analysis)
            }
            
        except Exception as e:
            logger.error(f"Product listing analysis failed: {e}")
            return {
                'listing_ready': False,
                'error': str(e),
                'recommendations': ["Please retake product photos and try again"]
            }
    
    async def analyze_delivery_verification(self, original_images: List, 
                                          delivery_images: List,
                                          order_info: Dict = None) -> Dict:
        """
        Complete analysis for delivery verification
        
        Args:
            original_images: Images from product listing
            delivery_images: Images of delivered product
            order_info: Optional order information
            
        Returns:
            Dict with delivery verification results
        """
        try:
            # Compare product condition
            condition_comparison = await self.quality_model.compare_product_condition(
                original_images, delivery_images
            )
            
            # Analyze delivery image quality
            delivery_quality = await self.quality_model.batch_quality_assessment(delivery_images)
            
            # Check for potential fraud indicators
            fraud_indicators = await self._check_fraud_indicators(
                delivery_images, condition_comparison
            )
            
            # Make final recommendation
            final_recommendation = self._make_delivery_recommendation(
                condition_comparison, delivery_quality, fraud_indicators
            )
            
            return {
                'verification_passed': condition_comparison.get('condition_acceptable', False),
                'condition_comparison': condition_comparison,
                'delivery_quality': delivery_quality,
                'fraud_indicators': fraud_indicators,
                'final_recommendation': final_recommendation,
                'confidence_level': self._calculate_delivery_confidence(condition_comparison),
                'suggested_actions': self._get_suggested_actions(final_recommendation)
            }
            
        except Exception as e:
            logger.error(f"Delivery verification analysis failed: {e}")
            return {
                'verification_passed': False,
                'error': str(e),
                'final_recommendation': 'MANUAL_REVIEW'
            }
    
    def _generate_listing_recommendations(self, quality_analysis: Dict, 
                                        detailed_defects: Dict) -> List[str]:
        """Generate specific recommendations for listing"""
        recommendations = []
        
        avg_quality = quality_analysis.get('average_quality', 0.0)
        
        if avg_quality >= 0.8:
            recommendations.append("✓ Excellent image quality - ready for premium listing")
        elif avg_quality >= 0.6:
            recommendations.append("✓ Good image quality - suitable for standard listing")
        else:
            recommendations.append("⚠ Image quality needs improvement")
            
            # Specific improvements
            if quality_analysis.get('minimum_quality', 1.0) < 0.4:
                recommendations.append("Replace lowest quality images")
            
            consistency = quality_analysis.get('quality_consistency', 1.0)
            if consistency < 0.7:
                recommendations.append("Ensure consistent lighting and angles across all images")
        
        # Defect-specific recommendations
        if detailed_defects:
            recommendations.append("Address the following issues:")
            for image_key, defects in detailed_defects.items():
                if defects.get('defects_found', 0) > 0:
                    recommendations.append(f"- {image_key}: Fix detected defects or mention in description")
        
        return recommendations
    
    def _calculate_trust_impact(self, quality_analysis: Dict) -> Dict:
        """Calculate impact on seller trust score"""
        avg_quality = quality_analysis.get('average_quality', 0.0)
        
        if avg_quality >= 0.8:
            impact = 'positive'
            score_change = +0.05
        elif avg_quality >= 0.6:
            impact = 'neutral'
            score_change = 0.0
        else:
            impact = 'negative'
            score_change = -0.02
        
        return {
            'impact': impact,
            'score_change': score_change,
            'reason': f"Image quality: {avg_quality:.2f}"
        }
    
    def _estimate_buyer_satisfaction(self, quality_analysis: Dict) -> Dict:
        """Estimate likely buyer satisfaction"""
        avg_quality = quality_analysis.get('average_quality', 0.0)
        consistency = quality_analysis.get('quality_consistency', 1.0)
        
        # Calculate satisfaction probability
        satisfaction_score = (avg_quality * 0.7 + consistency * 0.3)
        
        if satisfaction_score >= 0.8:
            satisfaction_level = 'high'
            estimated_rating = 4.5
        elif satisfaction_score >= 0.6:
            satisfaction_level = 'medium'
            estimated_rating = 3.8
        else:
            satisfaction_level = 'low'
            estimated_rating = 3.0
        
        return {
            'satisfaction_level': satisfaction_level,
            'estimated_rating': round(estimated_rating, 1),
            'confidence': min(0.9, satisfaction_score)
        }
    
    async def _check_fraud_indicators(self, delivery_images: List, 
                                    condition_comparison: Dict) -> List[str]:
        """Check for potential fraud indicators"""
        indicators = []
        
        # Poor quality delivery images might indicate fraud
        delivery_quality = await self.quality_model.batch_quality_assessment(delivery_images)
        if delivery_quality.get('average_quality', 1.0) < 0.3:
            indicators.append("Suspiciously poor quality delivery photos")
        
        # Significant condition mismatch
        condition_match = condition_comparison.get('condition_match', 1.0)
        if condition_match < 0.3:
            indicators.append("Severe mismatch between listing and delivery")
        
        # Too many new defects
        new_defects = condition_comparison.get('new_defects', [])
        if len(new_defects) >= 3:
            indicators.append("Multiple new defects not present in listing")
        
        return indicators
    
    def _make_delivery_recommendation(self, condition_comparison: Dict,
                                    delivery_quality: Dict, fraud_indicators: List) -> str:
        """Make final delivery recommendation"""
        condition_acceptable = condition_comparison.get('condition_acceptable', False)
        has_fraud_indicators = len(fraud_indicators) > 0
        
        if condition_acceptable and not has_fraud_indicators:
            return 'RELEASE_PAYMENT'
        elif condition_acceptable and has_fraud_indicators:
            return 'MANUAL_REVIEW'
        elif not condition_acceptable and not has_fraud_indicators:
            return 'REQUEST_EXPLANATION'
        else:
            return 'INITIATE_DISPUTE'
    
    def _calculate_delivery_confidence(self, condition_comparison: Dict) -> float:
        """Calculate confidence in delivery verification"""
        condition_match = condition_comparison.get('condition_match', 0.0)
        
        # Higher condition match = higher confidence
        confidence = min(0.95, condition_match * 0.8 + 0.2)
        
        return confidence
    
    def _get_suggested_actions(self, recommendation: str) -> List[str]:
        """Get specific actions based on recommendation"""
        actions = {
            'RELEASE_PAYMENT': [
                "Release payment to seller",
                "Mark order as completed",
                "Request buyer feedback"
            ],
            'MANUAL_REVIEW': [
                "Flag for human moderator review",
                "Hold payment temporarily",
                "Request additional information from both parties"
            ],
            'REQUEST_EXPLANATION': [
                "Contact seller for explanation",
                "Request additional photos if needed",
                "Hold payment pending resolution"
            ],
            'INITIATE_DISPUTE': [
                "Create formal dispute case",
                "Gather all evidence",
                "Notify both parties of dispute process"
            ]
        }
        
        return actions.get(recommendation, ["Review case manually"])
    
    async def cleanup(self):
        """Clean up all resources"""
        await self.quality_model.cleanup()

# Example usage
if __name__ == "__main__":
    async def test_quality_detection():
        analyzer = ProductQualityAnalyzer()
        
        try:
            # Test with sample images (replace with actual paths)
            # listing_analysis = await analyzer.analyze_product_listing(['sample1.jpg', 'sample2.jpg'])
            # print("Listing Analysis:", listing_analysis)
            
            print("Quality detection models ready for use")
            
        except Exception as e:
            print(f"Test failed: {e}")
        
        await analyzer.cleanup()
    
    # asyncio.run(test_quality_detection())