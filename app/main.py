"""
FastAPI AI Service - Complete Integration
Integrates image similarity, text analysis, and quality detection models
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import asyncio
import logging
from datetime import datetime
import json
import os
import tempfile
from pathlib import Path

# Import our AI models
from models.image_similarity import ImageSimilarityModel
from models.text_analysis import TextAnalysisModel
from models.quality_detection import ProductQualityAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app initialization
app = FastAPI(
    title="E-commerce AI Verification Service",
    description="AI-powered product verification, quality assessment, and delivery validation",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],  # Django origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global AI models (initialized on startup)
similarity_model: Optional[ImageSimilarityModel] = None
text_model: Optional[TextAnalysisModel] = None
quality_analyzer: Optional[ProductQualityAnalyzer] = None

# Request/Response Models
class ProductVerificationRequest(BaseModel):
    product_id: int
    title: str = ""
    description: str = ""
    category: Optional[str] = None
    seller_id: Optional[int] = None

class ProductVerificationResponse(BaseModel):
    product_id: int
    verification_status: str
    confidence_score: float
    quality_score: float
    text_consistency_score: float
    reference_match: bool
    similar_products: List[Dict] = []
    defects_detected: List[str] = []
    recommendations: List[str] = []
    trust_score_impact: Dict = {}
    processing_time: float

class ReviewAnalysisRequest(BaseModel):
    reviews: List[Dict]
    product_title: Optional[str] = None
    product_id: Optional[int] = None

class ReviewAnalysisResponse(BaseModel):
    overall_sentiment: str
    sentiment_score: float
    authenticity_rate: float
    total_reviews: int
    authentic_reviews: int
    average_rating: float
    insights: List[str]
    recommendation: str

class DeliveryVerificationRequest(BaseModel):
    order_id: int
    original_image_paths: List[str] = []

class DeliveryVerificationResponse(BaseModel):
    order_id: int
    verification_passed: bool
    condition_match_score: float
    quality_degradation: float
    new_defects: List[str] = []
    fraud_indicators: List[str] = []
    recommended_action: str
    confidence_level: float
    detailed_analysis: Dict = {}

# Startup/Shutdown Events
@app.on_event("startup")
async def startup_event():
    """Initialize AI models on startup"""
    global similarity_model, text_model, quality_analyzer
    
    try:
        logger.info("Initializing AI models...")
        
        # Initialize models
        similarity_model = ImageSimilarityModel()
        text_model = TextAnalysisModel()
        quality_analyzer = ProductQualityAnalyzer()
        
        logger.info("AI models initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize AI models: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown"""
    global similarity_model, text_model, quality_analyzer
    
    try:
        if similarity_model:
            await similarity_model.cleanup()
        if text_model:
            await text_model.cleanup()
        if quality_analyzer:
            await quality_analyzer.cleanup()
            
        logger.info("AI models cleaned up successfully")
        
    except Exception as e:
        logger.error(f"Error during cleanup: {e}")

# Utility Functions
async def save_uploaded_files(files: List[UploadFile]) -> List[str]:
    """Save uploaded files and return file paths"""
    file_paths = []
    
    for file in files:
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        
        # Save file content
        content = await file.read()
        temp_file.write(content)
        temp_file.close()
        
        file_paths.append(temp_file.name)
    
    return file_paths

def cleanup_temp_files(file_paths: List[str]):
    """Clean up temporary files"""
    for path in file_paths:
        try:
            os.unlink(path)
        except Exception as e:
            logger.warning(f"Failed to delete temp file {path}: {e}")

# Main API Endpoints

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "ai-verification",
        "timestamp": datetime.utcnow().isoformat(),
        "models_loaded": {
            "similarity_model": similarity_model is not None,
            "text_model": text_model is not None,
            "quality_analyzer": quality_analyzer is not None
        }
    }

@app.post("/verify-product", response_model=ProductVerificationResponse)
async def verify_product(
    background_tasks: BackgroundTasks,
    images: List[UploadFile] = File(..., description="Product images"),
    product_id: int = Form(...),
    title: str = Form(""),
    description: str = Form(""),
    category: Optional[str] = Form(None),
    seller_id: Optional[int] = Form(None)
):
    """
    Complete product verification including:
    - Image quality assessment
    - Authenticity verification
    - Text-image consistency
    - Defect detection
    """
    start_time = datetime.utcnow()
    temp_files = []
    
    try:
        # Validate inputs
        if not images:
            raise HTTPException(status_code=400, detail="At least one image is required")
        
        # Save uploaded images
        temp_files = await save_uploaded_files(images)
        
        # Run quality analysis
        logger.info(f"Starting verification for product {product_id}")
        quality_analysis = await quality_analyzer.analyze_product_listing(
            temp_files,
            {"title": title, "description": description, "category": category}
        )
        
        # Run text analysis if description provided
        text_consistency_score = 0.5  # Default
        if description and temp_files:
            # Extract image features (simplified - in practice you'd use computer vision)
            image_features = ["product", "item"]  # Placeholder
            text_consistency_score = await text_model.check_text_image_consistency(
                description, image_features
            )
        
        # Check for similar products (placeholder - would need reference database)
        similar_products = []
        reference_match = quality_analysis.get('overall_quality', 0) > 0.7
        
        # Calculate overall verification score
        quality_score = quality_analysis.get('overall_quality', 0.0)
        confidence_score = (quality_score * 0.6 + text_consistency_score * 0.4)
        
        # Determine verification status
        if confidence_score >= 0.8 and quality_analysis.get('listing_ready', False):
            status = "VERIFIED"
        elif confidence_score >= 0.6:
            status = "NEEDS_REVIEW"
        else:
            status = "REJECTED"
        
        # Extract defects
        defects_detected = []
        if 'detailed_defects' in quality_analysis:
            for image_defects in quality_analysis['detailed_defects'].values():
                if image_defects.get('defects'):
                    defects_detected.extend(image_defects['defects'].keys())
        
        # Calculate processing time
        processing_time = (datetime.utcnow() - start_time).total_seconds()
        
        # Schedule cleanup of temp files
        background_tasks.add_task(cleanup_temp_files, temp_files)
        
        return ProductVerificationResponse(
            product_id=product_id,
            verification_status=status,
            confidence_score=confidence_score,
            quality_score=quality_score,
            text_consistency_score=text_consistency_score,
            reference_match=reference_match,
            similar_products=similar_products,
            defects_detected=list(set(defects_detected)),  # Remove duplicates
            recommendations=quality_analysis.get('recommendations', []),
            trust_score_impact=quality_analysis.get('trust_score_impact', {}),
            processing_time=processing_time
        )
        
    except Exception as e:
        # Clean up temp files on error
        cleanup_temp_files(temp_files)
        logger.error(f"Product verification failed: {e}")
        raise HTTPException(status_code=500, detail=f"Verification failed: {str(e)}")

@app.post("/analyze-reviews", response_model=ReviewAnalysisResponse)
async def analyze_reviews(request: ReviewAnalysisRequest):
    """
    Analyze product reviews for sentiment and authenticity
    """
    try:
        if not request.reviews:
            raise HTTPException(status_code=400, detail="At least one review is required")
        
        logger.info(f"Analyzing {len(request.reviews)} reviews")
        
        # Aggregate review analysis
        analysis_result = await text_model.aggregate_review_insights(request.reviews)
        
        return ReviewAnalysisResponse(
            overall_sentiment=analysis_result.get('overall_sentiment', 'neutral'),
            sentiment_score=analysis_result.get('sentiment_score', 0.5),
            authenticity_rate=analysis_result.get('authenticity_rate', 1.0),
            total_reviews=analysis_result.get('total_reviews', 0),
            authentic_reviews=analysis_result.get('authentic_reviews', 0),
            average_rating=analysis_result.get('average_rating', 0.0),
            insights=analysis_result.get('insights', []),
            recommendation=analysis_result.get('recommendation', 'No recommendation')
        )
        
    except Exception as e:
        logger.error(f"Review analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/verify-delivery", response_model=DeliveryVerificationResponse)
async def verify_delivery(
    background_tasks: BackgroundTasks,
    delivery_images: List[UploadFile] = File(..., description="Delivery images"),
    order_id: int = Form(...),
    original_image_paths: Optional[str] = Form(None, description="JSON array of original image paths")
):
    """
    Verify delivered product matches original listing
    """
    temp_files = []
    
    try:
        # Validate inputs
        if not delivery_images:
            raise HTTPException(status_code=400, detail="At least one delivery image is required")
        
        # Save uploaded delivery images
        temp_files = await save_uploaded_files(delivery_images)
        
        # Parse original image paths
        original_paths = []
        if original_image_paths:
            try:
                original_paths = json.loads(original_image_paths)
            except json.JSONDecodeError:
                logger.warning("Invalid JSON for original_image_paths")
                original_paths = []
        
        logger.info(f"Verifying delivery for order {order_id}")
        
        # Run delivery verification analysis
        if original_paths:
            verification_result = await quality_analyzer.analyze_delivery_verification(
                original_paths, temp_files, {"order_id": order_id}
            )
        else:
            # If no original images provided, just analyze delivery quality
            delivery_quality = await quality_analyzer.quality_model.batch_quality_assessment(temp_files)
            verification_result = {
                'verification_passed': delivery_quality.get('suitable_for_listing', False),
                'condition_comparison': {
                    'condition_match': 0.5,  # Neutral if can't compare
                    'quality_change': 0.0,
                    'new_defects': []
                },
                'delivery_quality': delivery_quality,
                'fraud_indicators': [],
                'final_recommendation': 'MANUAL_REVIEW',
                'confidence_level': 0.5
            }
        
        # Extract response data
        condition_comparison = verification_result.get('condition_comparison', {})
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_files, temp_files)
        
        return DeliveryVerificationResponse(
            order_id=order_id,
            verification_passed=verification_result.get('verification_passed', False),
            condition_match_score=condition_comparison.get('condition_match', 0.0),
            quality_degradation=abs(condition_comparison.get('quality_change', 0.0)),
            new_defects=condition_comparison.get('new_defects', []),
            fraud_indicators=verification_result.get('fraud_indicators', []),
            recommended_action=verification_result.get('final_recommendation', 'MANUAL_REVIEW'),
            confidence_level=verification_result.get('confidence_level', 0.5),
            detailed_analysis=verification_result
        )
        
    except Exception as e:
        # Clean up temp files on error
        cleanup_temp_files(temp_files)
        logger.error(f"Delivery verification failed: {e}")
        raise HTTPException(status_code=500, detail=f"Verification failed: {str(e)}")

@app.post("/check-text-image-consistency")
async def check_text_image_consistency(
    images: List[UploadFile] = File(...),
    text: str = Form(...),
    context: Optional[str] = Form(None)
):
    """
    Check consistency between text description and images
    """
    temp_files = []
    
    try:
        # Save uploaded images
        temp_files = await save_uploaded_files(images)
        
        # Extract image features (simplified version)
        # In a full implementation, you'd use computer vision to extract actual features
        image_features = ["product", "item", "object"]  # Placeholder
        
        # Check consistency
        consistency_score = await text_model.check_text_image_consistency(text, image_features)
        
        # Clean up
        cleanup_temp_files(temp_files)
        
        return {
            "consistency_score": consistency_score,
            "consistent": consistency_score >= 0.7,
            "message": "High consistency" if consistency_score >= 0.7 else 
                      "Medium consistency" if consistency_score >= 0.5 else "Low consistency"
        }
        
    except Exception as e:
        cleanup_temp_files(temp_files)
        logger.error(f"Text-image consistency check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Consistency check failed: {str(e)}")

@app.post("/analyze-single-review")
async def analyze_single_review(
    review_text: str = Form(...),
    product_title: Optional[str] = Form(None),
    user_history: Optional[str] = Form(None, description="JSON array of user's previous reviews")
):
    """
    Analyze a single review for authenticity and sentiment
    """
    try:
        # Parse user history if provided
        history_list = []
        if user_history:
            try:
                history_list = json.loads(user_history)
            except json.JSONDecodeError:
                logger.warning("Invalid JSON for user_history")
        
        # Analyze review authenticity
        authenticity_result = await text_model.analyze_review_authenticity(
            review_text, product_title or "", history_list
        )
        
        # Analyze sentiment
        sentiment_result = await text_model.analyze_sentiment(review_text)
        
        return {
            "authenticity": authenticity_result,
            "sentiment": sentiment_result,
            "overall_assessment": {
                "trustworthy": authenticity_result.get('authentic', False) and 
                             authenticity_result.get('authenticity_score', 0) >= 0.7,
                "recommended_action": authenticity_result.get('recommended_action', 'review')
            }
        }
        
    except Exception as e:
        logger.error(f"Single review analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/detect-image-defects")
async def detect_image_defects(
    background_tasks: BackgroundTasks,
    images: List[UploadFile] = File(...),
    defect_types: Optional[str] = Form(None, description="JSON array of specific defect types to detect")
):
    """
    Detect specific defects in product images
    """
    temp_files = []
    
    try:
        # Save uploaded images
        temp_files = await save_uploaded_files(images)
        
        # Parse defect types if provided
        specific_defects = None
        if defect_types:
            try:
                specific_defects = json.loads(defect_types)
            except json.JSONDecodeError:
                logger.warning("Invalid JSON for defect_types")
        
        # Analyze each image for defects
        all_defects = []
        for i, image_path in enumerate(temp_files):
            defect_result = await quality_analyzer.quality_model.detect_specific_defects(
                image_path, specific_defects
            )
            defect_result['image_index'] = i
            all_defects.append(defect_result)
        
        # Aggregate results
        total_defects = sum(result.get('defects_found', 0) for result in all_defects)
        severity_scores = [result.get('severity_score', 0.0) for result in all_defects]
        avg_severity = sum(severity_scores) / len(severity_scores) if severity_scores else 0.0
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_files, temp_files)
        
        return {
            "total_images_analyzed": len(temp_files),
            "total_defects_found": total_defects,
            "average_severity_score": avg_severity,
            "overall_condition": "excellent" if avg_severity < 0.2 else
                               "good" if avg_severity < 0.5 else
                               "poor" if avg_severity < 0.8 else "damaged",
            "detailed_results": all_defects,
            "recommendations": [
                "Product is in excellent condition" if avg_severity < 0.2 else
                "Minor defects detected, consider mentioning in description" if avg_severity < 0.5 else
                "Significant defects detected, price accordingly" if avg_severity < 0.8 else
                "Product may not be suitable for sale without repair"
            ]
        }
        
    except Exception as e:
        cleanup_temp_files(temp_files)
        logger.error(f"Defect detection failed: {e}")
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

@app.post("/batch-quality-assessment")
async def batch_quality_assessment(
    background_tasks: BackgroundTasks,
    images: List[UploadFile] = File(...),
    assessment_type: str = Form("listing", description="'listing' or 'delivery'")
):
    """
    Perform batch quality assessment on multiple images
    """
    temp_files = []
    
    try:
        # Save uploaded images
        temp_files = await save_uploaded_files(images)
        
        # Run batch quality assessment
        quality_result = await quality_analyzer.quality_model.batch_quality_assessment(temp_files)
        
        # Add assessment-specific recommendations
        if assessment_type == "listing":
            listing_ready = quality_result.get('suitable_for_listing', False)
            quality_result['listing_recommendations'] = [
                "✓ Ready for listing" if listing_ready else "⚠ Improve image quality before listing",
                f"Average quality: {quality_result.get('average_quality', 0.0):.2f}/1.0"
            ]
        elif assessment_type == "delivery":
            avg_quality = quality_result.get('average_quality', 0.0)
            quality_result['delivery_assessment'] = {
                "condition": "excellent" if avg_quality > 0.8 else
                           "good" if avg_quality > 0.6 else
                           "fair" if avg_quality > 0.4 else "poor",
                "suitable_for_acceptance": avg_quality > 0.5
            }
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_files, temp_files)
        
        return quality_result
        
    except Exception as e:
        cleanup_temp_files(temp_files)
        logger.error(f"Batch quality assessment failed: {e}")
        raise HTTPException(status_code=500, detail=f"Assessment failed: {str(e)}")

@app.get("/model-info")
async def get_model_info():
    """
    Get information about loaded AI models
    """
    return {
        "models": {
            "image_similarity": {
                "loaded": similarity_model is not None,
                "model_type": "CLIP ViT-B/32",
                "capabilities": ["product matching", "similarity search", "authenticity verification"]
            },
            "text_analysis": {
                "loaded": text_model is not None,
                "model_type": "BERT-based (sentence-transformers)",
                "capabilities": ["sentiment analysis", "review authenticity", "text-image consistency"]
            },
            "quality_detection": {
                "loaded": quality_analyzer is not None,
                "model_type": "EfficientNet + Computer Vision",
                "capabilities": ["defect detection", "quality assessment", "condition comparison"]
            }
        },
        "supported_operations": [
            "product verification",
            "review analysis", 
            "delivery verification",
            "quality assessment",
            "defect detection"
        ],
        "version": "1.0.0"
    }

# Error Handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "message": exc.detail,
            "timestamp": datetime.utcnow().isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": True,
            "message": "Internal server error",
            "timestamp": datetime.utcnow().isoformat()
        }
    )

# Additional utility endpoints for debugging
@app.get("/")
async def root():
    """
    Root endpoint with API information
    """
    return {
        "service": "E-commerce AI Verification Service",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "product_verification": "/verify-product",
            "review_analysis": "/analyze-reviews", 
            "delivery_verification": "/verify-delivery",
            "quality_assessment": "/batch-quality-assessment",
            "defect_detection": "/detect-image-defects",
            "health_check": "/health",
            "documentation": "/docs"
        },
        "description": "AI-powered verification system for e-commerce platforms"
    }

if __name__ == "__main__":
    import uvicorn
    
    # Configuration
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 8001))
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    
    # Run server
    uvicorn.run(
        "main:app" if not DEBUG else "main:app",
        host=HOST,
        port=PORT,
        reload=DEBUG,
        workers=1,  # Important: Use 1 worker to avoid model loading issues
        log_level="info"
    )