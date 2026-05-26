"""
Annotation service for generating detailed analysis of detected lesions
Uses Ollama to create medical annotations
Includes auto-detection of disease type from image characteristics
"""

from typing import Dict, Any, Optional, List
from app.core.logger import get_logger
from app.services.ollama_service import ollama_service
from app.prompts.analysis_prompt import get_analysis_prompt, get_system_prompt
from app.core.config import settings
import cv2
import numpy as np

logger = get_logger(__name__)

class AnnotationService:
    """Service for generating lesion annotations with auto-disease detection"""
    
    @staticmethod
    async def auto_detect_disease_type(
        original_path: str,
        deepfake_path: str,
        regions: List[Dict[str, Any]],
        session_id: str
    ) -> str:
        """
        Auto-detect disease type from image characteristics
        
        Args:
            original_path: Path to original image
            deepfake_path: Path to deepfake image
            regions: List of detected regions
            session_id: Session ID for logging
        
        Returns:
            Detected disease type code (adenocarcinoma_rul, squamous_cell_hilum, or metastatic_bilateral)
        """
        try:
            logger.info(f"[{session_id}] Starting auto-disease detection")
            
            # Load images
            original = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)
            deepfake = cv2.imread(deepfake_path, cv2.IMREAD_GRAYSCALE)
            
            if original is None or deepfake is None:
                logger.warning(f"[{session_id}] Could not load images for detection, defaulting to metastatic_bilateral")
                return 'metastatic_bilateral'
            
            # Analyze detected regions
            num_regions = len(regions)
            region_characteristics = AnnotationService._analyze_region_characteristics(
                regions, original, deepfake, session_id
            )
            
            logger.info(f"[{session_id}] Region analysis: {region_characteristics}")
            
            # Rule-based classification
            detected_disease = AnnotationService._classify_by_characteristics(
                num_regions=num_regions,
                characteristics=region_characteristics,
                session_id=session_id
            )
            
            logger.info(f"[{session_id}] Auto-detected disease: {detected_disease}")
            return detected_disease
        
        except Exception as e:
            logger.error(f"[{session_id}] Error in auto-detection: {str(e)}, defaulting to metastatic_bilateral")
            return 'metastatic_bilateral'
    
    @staticmethod
    def _analyze_region_characteristics(
        regions: List[Dict[str, Any]],
        original: np.ndarray,
        deepfake: np.ndarray,
        session_id: str
    ) -> Dict[str, Any]:
        """
        Analyze characteristics of detected regions
        
        Checks:
        - Number of regions
        - Size of regions
        - Location patterns
        - Intensity characteristics
        """
        try:
            logger.info(f"[{session_id}] Analyzing {len(regions)} regions")
            
            characteristics = {
                'num_regions': len(regions),
                'total_area': 0,
                'avg_area': 0,
                'max_area': 0,
                'min_area': float('inf'),
                'size_variance': 0,
                'avg_intensity_change': 0,
                'bilateral_distribution': False,
                'largest_region_area': 0,
                'region_sizes': []
            }
            
            if not regions:
                return characteristics
            
            # Collect statistics
            total_area = 0
            intensities = []
            left_regions = 0
            right_regions = 0
            
            for region in regions:
                bbox = region['bounding_box']
                area = bbox['area']
                intensity = region['intensity_change_mean']
                
                total_area += area
                intensities.append(intensity)
                characteristics['region_sizes'].append(area)
                
                # Check location (rough left/right split)
                if bbox['x1'] < original.shape[1] // 2:
                    left_regions += 1
                else:
                    right_regions += 1
            
            # Calculate statistics
            characteristics['total_area'] = int(total_area)
            characteristics['avg_area'] = int(total_area / len(regions)) if regions else 0
            characteristics['max_area'] = int(max([r['bounding_box']['area'] for r in regions]))
            characteristics['min_area'] = int(min([r['bounding_box']['area'] for r in regions]))
            characteristics['largest_region_area'] = int(max([r['bounding_box']['area'] for r in regions]))
            characteristics['avg_intensity_change'] = np.mean(intensities) if intensities else 0
            characteristics['size_variance'] = float(np.var(characteristics['region_sizes'])) if len(characteristics['region_sizes']) > 1 else 0
            characteristics['bilateral_distribution'] = (left_regions > 0 and right_regions > 0)
            
            logger.info(f"[{session_id}] Characteristics: num={len(regions)}, avg_area={characteristics['avg_area']}, bilateral={characteristics['bilateral_distribution']}")
            
            return characteristics
        
        except Exception as e:
            logger.error(f"[{session_id}] Error analyzing characteristics: {str(e)}")
            return {
                'num_regions': len(regions),
                'total_area': 0,
                'bilateral_distribution': False
            }
    
    @staticmethod
    def _classify_by_characteristics(
        num_regions: int,
        characteristics: Dict[str, Any],
        session_id: str
    ) -> str:
        """
        Classify disease type based on region characteristics
        
        Decision Logic:
        - 1 large region (>2000 pixels) → adenocarcinoma_rul (single nodule)
        - 1 large region with thick walls → squamous_cell_hilum (cavitary mass)
        - Multiple regions (5+) bilateral → metastatic_bilateral
        - Multiple regions small → metastatic_bilateral (fallback)
        """
        try:
            logger.info(f"[{session_id}] Classifying disease type:")
            logger.info(f"  - Num regions: {num_regions}")
            logger.info(f"  - Avg area: {characteristics.get('avg_area', 0)}")
            logger.info(f"  - Max area: {characteristics.get('max_area', 0)}")
            logger.info(f"  - Bilateral: {characteristics.get('bilateral_distribution', False)}")
            logger.info(f"  - Size variance: {characteristics.get('size_variance', 0)}")
            
            # MULTIPLE REGIONS (≥5)
            if num_regions >= 5:
                logger.info(f"[{session_id}] → Metastatic (multiple regions)")
                return 'metastatic_bilateral'
            
            # SINGLE LARGE REGION (likely adenocarcinoma or cavitary mass)
            elif num_regions == 1:
                max_area = characteristics.get('max_area', 0)
                
                # Large region (>3000 pixels) with high intensity change
                if max_area > 3000 and characteristics.get('avg_intensity_change', 0) > 40:
                    logger.info(f"[{session_id}] → Squamous Cell Cavitary (large mass, high intensity)")
                    return 'squamous_cell_hilum'
                
                # Medium-large region → adenocarcinoma
                elif max_area > 1500:
                    logger.info(f"[{session_id}] → Adenocarcinoma RUL (single nodule)")
                    return 'adenocarcinoma_rul'
                
                # Small-medium region
                else:
                    logger.info(f"[{session_id}] → Adenocarcinoma RUL (small nodule)")
                    return 'adenocarcinoma_rul'
            
            # 2-4 REGIONS
            elif 2 <= num_regions <= 4:
                # Check if bilateral
                if characteristics.get('bilateral_distribution', False):
                    logger.info(f"[{session_id}] → Metastatic (bilateral distribution)")
                    return 'metastatic_bilateral'
                
                # Check size variance (metastatic should have varied sizes)
                size_variance = characteristics.get('size_variance', 0)
                if size_variance > 500000:  # High variance
                    logger.info(f"[{session_id}] → Metastatic (high size variance)")
                    return 'metastatic_bilateral'
                
                # Otherwise adenocarcinoma or cavitary
                max_area = characteristics.get('max_area', 0)
                if max_area > 2500:
                    logger.info(f"[{session_id}] → Squamous Cell (cavitary, few regions)")
                    return 'squamous_cell_hilum'
                else:
                    logger.info(f"[{session_id}] → Adenocarcinoma RUL (few nodules)")
                    return 'adenocarcinoma_rul'
            
            # FALLBACK
            else:
                logger.info(f"[{session_id}] → Metastatic (fallback)")
                return 'metastatic_bilateral'
        
        except Exception as e:
            logger.error(f"[{session_id}] Error in classification: {str(e)}, defaulting to metastatic_bilateral")
            return 'metastatic_bilateral'
    
    @staticmethod
    async def generate_annotation(
        detected_disease: str,
        region_data: Dict[str, Any],
        session_id: str
    ) -> Dict[str, Any]:
        """
        Generate annotation for a detected lesion region
        Uses auto-detected disease type, not user input
        
        Args:
            detected_disease: Auto-detected disease type
            region_data: Bounding box and region data
            session_id: Session ID for logging
        
        Returns:
            Dictionary with annotation
        """
        try:
            logger.info(f"[{session_id}] Generating annotation for auto-detected disease: {detected_disease}")
            
            # Get analysis prompt
            prompt_data = get_analysis_prompt(detected_disease)
            if not prompt_data:
                raise ValueError(f"No analysis prompt found for disease: {detected_disease}")
            
            # Prepare prompt with region data
            analysis_prompt = prompt_data['analysis_prompt'].format(
                y1=region_data['bounding_box']['y1'],
                x1=region_data['bounding_box']['x1'],
                y2=region_data['bounding_box']['y2'],
                x2=region_data['bounding_box']['x2'],
                width=region_data['bounding_box']['width'],
                height=region_data['bounding_box']['height'],
                size_mm=AnnotationService._estimate_mm_size(
                    region_data['bounding_box']['width'],
                    region_data['bounding_box']['height']
                ),
                confidence=region_data['bounding_box']['confidence'],
                pixel_diff_count=region_data['pixel_difference_count'],
                pixel_diff_percentage=region_data['pixel_difference_percentage'],
                intensity_mean=region_data['intensity_change_mean'],
                intensity_std=region_data['intensity_change_std']
            )
            
            # Send to Ollama
            logger.info(f"[{session_id}] Sending analysis prompt to Ollama")
            
            ollama_response = await ollama_service.generate_text(
                prompt=analysis_prompt,
                session_id=session_id
            )
            
            if not ollama_response.get('success'):
                logger.error(f"[{session_id}] Ollama annotation generation failed")
                return {
                    'success': False,
                    'error': ollama_response.get('error', 'Unknown error')
                }
            
            logger.info(f"[{session_id}] Annotation generated successfully")
            
            return {
                'success': True,
                'detected_disease': detected_disease,
                'disease_name': settings.DISEASE_TYPES.get(detected_disease, {}).get('name', 'Unknown'),
                'bounding_box': region_data['bounding_box'],
                'analysis': ollama_response.get('response', ''),
                'model': settings.OLLAMA_MODEL,
                'confidence': region_data['bounding_box']['confidence']
            }
        
        except Exception as e:
            logger.error(f"[{session_id}] Error generating annotation: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    @staticmethod
    async def generate_annotations_for_all_regions(
        detected_disease: str,
        regions: list,
        session_id: str
    ) -> Dict[str, Any]:
        """
        Generate annotations for all detected regions
        Uses auto-detected disease type
        
        Args:
            detected_disease: Auto-detected disease type
            regions: List of region dictionaries
            session_id: Session ID
        
        Returns:
            Dictionary with all annotations
        """
        try:
            logger.info(f"[{session_id}] Generating annotations for {len(regions)} regions with detected disease: {detected_disease}")
            
            annotations = []
            
            for idx, region in enumerate(regions):
                logger.info(f"[{session_id}] Generating annotation {idx+1}/{len(regions)}")
                
                annotation = await AnnotationService.generate_annotation(
                    detected_disease=detected_disease,  # Pass auto-detected, not user-input
                    region_data=region,
                    session_id=session_id
                )
                
                annotations.append(annotation)
            
            logger.info(f"[{session_id}] All annotations generated successfully")
            
            return {
                'success': True,
                'total_annotations': len(annotations),
                'detected_disease': detected_disease,
                'annotations': annotations
            }
        
        except Exception as e:
            logger.error(f"[{session_id}] Error generating all annotations: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    @staticmethod
    def _estimate_mm_size(width_px: int, height_px: int) -> str:
        """
        Estimate size in millimeters
        Standard CT slice: 512x512 pixels ≈ 400x400 mm
        """
        try:
            # Rough conversion: 1 pixel ≈ 0.78 mm for standard CT
            mm_per_pixel = 0.78
            
            width_mm = int(width_px * mm_per_pixel)
            height_mm = int(height_px * mm_per_pixel)
            
            return f"{width_mm}x{height_mm}mm"
        
        except Exception:
            return "Unknown"

# Global instance
annotation_service = AnnotationService()