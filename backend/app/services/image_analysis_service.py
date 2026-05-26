"""
Image analysis service for comparing original and deepfake images
Performs pixel-level difference detection and generates bounding boxes
"""

import numpy as np
import cv2
from PIL import Image
from typing import Tuple, List, Dict, Any, Optional
from dataclasses import dataclass
from app.core.logger import get_logger

logger = get_logger(__name__)

@dataclass
class BoundingBox:
    """Bounding box data class"""
    x1: int
    y1: int
    x2: int
    y2: int
    width: int
    height: int
    confidence: float
    area: int
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'x1': self.x1,
            'y1': self.y1,
            'x2': self.x2,
            'y2': self.y2,
            'width': self.width,
            'height': self.height,
            'confidence': round(self.confidence, 3),
            'area': self.area
        }

@dataclass
class DifferenceRegion:
    """Detected difference region"""
    bounding_box: BoundingBox
    pixel_difference_count: int
    pixel_difference_percentage: float
    intensity_change_mean: float
    intensity_change_std: float
    region_type: str  # 'lesion', 'artifact', 'noise'
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'bounding_box': self.bounding_box.to_dict(),
            'pixel_difference_count': self.pixel_difference_count,
            'pixel_difference_percentage': round(self.pixel_difference_percentage, 2),
            'intensity_change_mean': round(self.intensity_change_mean, 2),
            'intensity_change_std': round(self.intensity_change_std, 2),
            'region_type': self.region_type
        }

class ImageAnalysisService:
    """Service for analyzing and comparing CT images"""
    
    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        """Load image and convert to grayscale for analysis"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            # Convert to grayscale for analysis
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            logger.info(f"Loaded image: {image_path}, shape: {gray.shape}")
            return gray
        
        except Exception as e:
            logger.error(f"Error loading image: {str(e)}")
            raise
    
    @staticmethod
    def normalize_images(
        original: np.ndarray,
        deepfake: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Normalize images to same size and scale"""
        try:
            # Ensure same dimensions
            if original.shape != deepfake.shape:
                height = min(original.shape[0], deepfake.shape[0])
                width = min(original.shape[1], deepfake.shape[1])
                
                original = original[:height, :width]
                deepfake = deepfake[:height, :width]
                
                logger.info(f"Resized images to: {height}x{width}")
            
            # Normalize to 0-255 range
            original = cv2.normalize(original, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            deepfake = cv2.normalize(deepfake, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            
            return original, deepfake
        
        except Exception as e:
            logger.error(f"Error normalizing images: {str(e)}")
            raise
    
    @staticmethod
    def compute_pixel_difference(
        original: np.ndarray,
        deepfake: np.ndarray,
        threshold: int = 15
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute pixel-level differences between images
        
        Args:
            original: Original image (grayscale)
            deepfake: Deepfake image (grayscale)
            threshold: Difference threshold (0-255)
        
        Returns:
            Tuple of (difference_mask, difference_magnitude)
        """
        try:
            logger.info("Computing pixel-level differences")
            
            # Calculate absolute difference
            difference = cv2.absdiff(original.astype(np.float32), deepfake.astype(np.float32))
            
            # Create binary mask (pixels above threshold)
            _, binary_mask = cv2.threshold(difference, threshold, 255, cv2.THRESH_BINARY)
            binary_mask = binary_mask.astype(np.uint8)
            
            logger.info(f"Found {np.count_nonzero(binary_mask)} differing pixels")
            
            return binary_mask, difference
        
        except Exception as e:
            logger.error(f"Error computing pixel difference: {str(e)}")
            raise
    
    @staticmethod
    def compute_cross_vector_analysis(
        original: np.ndarray,
        deepfake: np.ndarray
    ) -> np.ndarray:
        """
        Perform cross-vector analysis using gradient computation
        Detects edges and structural changes
        
        Args:
            original: Original image
            deepfake: Deepfake image
        
        Returns:
            Vector magnitude map
        """
        try:
            logger.info("Performing cross-vector analysis")
            
            # Compute gradients for both images
            gx_orig = cv2.Sobel(original, cv2.CV_64F, 1, 0, ksize=3)
            gy_orig = cv2.Sobel(original, cv2.CV_64F, 0, 1, ksize=3)
            
            gx_deep = cv2.Sobel(deepfake, cv2.CV_64F, 1, 0, ksize=3)
            gy_deep = cv2.Sobel(deepfake, cv2.CV_64F, 0, 1, ksize=3)
            
            # Compute gradient magnitude
            mag_orig = np.sqrt(gx_orig**2 + gy_orig**2)
            mag_deep = np.sqrt(gx_deep**2 + gy_deep**2)
            
            # Compute difference in gradients (edge changes)
            vector_diff = np.abs(mag_orig - mag_deep)
            
            # Normalize
            vector_diff = cv2.normalize(vector_diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            
            logger.info("Cross-vector analysis completed")
            return vector_diff
        
        except Exception as e:
            logger.error(f"Error in cross-vector analysis: {str(e)}")
            raise
    
    @staticmethod
    def detect_difference_regions(
        difference_mask: np.ndarray,
        vector_diff: np.ndarray,
        original: np.ndarray,
        deepfake: np.ndarray,
        min_area: int = 100
    ) -> List[DifferenceRegion]:
        """
        Detect connected components and generate bounding boxes
        
        Args:
            difference_mask: Binary mask of differences
            vector_diff: Vector difference map
            original: Original image
            deepfake: Deepfake image
            min_area: Minimum area to consider as region
        
        Returns:
            List of DifferenceRegion objects
        """
        try:
            logger.info("Detecting difference regions")
            
            # Morphological operations to clean up mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(difference_mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            logger.info(f"Found {len(contours)} potential regions")
            
            regions = []
            total_pixels = mask.shape[0] * mask.shape[1]
            
            for idx, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                
                # Filter by minimum area
                if area < min_area:
                    continue
                
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                
                # Create region of interest
                roi_original = original[y:y+h, x:x+w]
                roi_deepfake = deepfake[y:y+h, x:x+w]
                roi_diff = difference_mask[y:y+h, x:x+w]
                
                # Calculate statistics
                pixel_diff_count = np.count_nonzero(roi_diff)
                pixel_diff_percentage = (pixel_diff_count / area) * 100 if area > 0 else 0
                
                intensity_change = np.abs(roi_original.astype(np.float32) - roi_deepfake.astype(np.float32))
                intensity_mean = np.mean(intensity_change)
                intensity_std = np.std(intensity_change)
                
                # Calculate confidence (higher difference = higher confidence)
                confidence = min(pixel_diff_percentage / 100.0, 1.0)
                
                # Determine region type based on characteristics
                region_type = ImageAnalysisService._classify_region(
                    roi_diff, intensity_mean, pixel_diff_percentage
                )
                
                # Create bounding box
                bbox = BoundingBox(
                    x1=x,
                    y1=y,
                    x2=x + w,
                    y2=y + h,
                    width=w,
                    height=h,
                    confidence=confidence,
                    area=int(area)
                )
                
                # Create region
                region = DifferenceRegion(
                    bounding_box=bbox,
                    pixel_difference_count=int(pixel_diff_count),
                    pixel_difference_percentage=float(pixel_diff_percentage),
                    intensity_change_mean=float(intensity_mean),
                    intensity_change_std=float(intensity_std),
                    region_type=region_type
                )
                
                regions.append(region)
                
                logger.info(f"Region {idx+1}: area={area}, confidence={confidence:.2f}, type={region_type}")
            
            # Sort by area (largest first)
            regions.sort(key=lambda r: r.bounding_box.area, reverse=True)
            
            logger.info(f"Detected {len(regions)} valid difference regions")
            return regions
        
        except Exception as e:
            logger.error(f"Error detecting regions: {str(e)}")
            raise
    
    @staticmethod
    def _classify_region(
        roi_mask: np.ndarray,
        intensity_mean: float,
        diff_percentage: float
    ) -> str:
        """Classify region type based on characteristics"""
        try:
            # Lesion: high intensity change, high difference percentage
            if intensity_mean > 50 and diff_percentage > 30:
                return "lesion"
            
            # Artifact: moderate changes
            elif intensity_mean > 20 and diff_percentage > 15:
                return "artifact"
            
            # Noise: low changes
            else:
                return "noise"
        
        except Exception as e:
            logger.warning(f"Error classifying region: {str(e)}")
            return "unknown"
    
    @staticmethod
    def compare_images(
        original_path: str,
        deepfake_path: str,
        threshold: int = 15,
        min_area: int = 100
    ) -> Dict[str, Any]:
        """
        Complete image comparison pipeline
        
        Args:
            original_path: Path to original image
            deepfake_path: Path to deepfake image
            threshold: Pixel difference threshold
            min_area: Minimum region area
        
        Returns:
            Dictionary with analysis results
        """
        try:
            logger.info("Starting image comparison analysis")
            
            # Load images
            original = ImageAnalysisService.load_image(original_path)
            deepfake = ImageAnalysisService.load_image(deepfake_path)
            
            # Normalize
            original, deepfake = ImageAnalysisService.normalize_images(original, deepfake)
            
            # Compute pixel differences
            diff_mask, diff_magnitude = ImageAnalysisService.compute_pixel_difference(
                original, deepfake, threshold
            )
            
            # Compute cross-vector analysis
            vector_diff = ImageAnalysisService.compute_cross_vector_analysis(original, deepfake)
            
            # Detect regions
            regions = ImageAnalysisService.detect_difference_regions(
                diff_mask, vector_diff, original, deepfake, min_area
            )
            
            # Create output
            result = {
                'success': True,
                'total_regions': len(regions),
                'image_dimensions': {
                    'height': original.shape[0],
                    'width': original.shape[1]
                },
                'pixel_statistics': {
                    'total_pixels': int(original.shape[0] * original.shape[1]),
                    'differing_pixels': int(np.count_nonzero(diff_mask)),
                    'difference_percentage': float((np.count_nonzero(diff_mask) / (original.shape[0] * original.shape[1])) * 100)
                },
                'regions': [region.to_dict() for region in regions],
                'bounding_boxes': [region.bounding_box.to_dict() for region in regions],
                'vector_statistics': {
                    'mean_gradient_change': float(np.mean(vector_diff)),
                    'std_gradient_change': float(np.std(vector_diff)),
                    'max_gradient_change': float(np.max(vector_diff))
                }
            }
            
            logger.info(f"Image comparison completed: {len(regions)} regions detected")
            return result
        
        except Exception as e:
            logger.error(f"Error in image comparison: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }

# Global instance
image_analysis_service = ImageAnalysisService()