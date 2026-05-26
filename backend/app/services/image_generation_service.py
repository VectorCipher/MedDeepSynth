"""
Image generation service for creating deepfakes
Uses Ollama for analysis and PIL/OpenCV for image manipulation
"""

import os
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import numpy as np
import cv2
from typing import Tuple, Dict, Any, Optional
from datetime import datetime
from app.core.config import settings
from app.core.logger import get_logger
from app.prompts.generation_prompts import get_prompt

logger = get_logger(__name__)

class ImageGenerationService:
    """Service for generating deepfake CT images"""
    
    @staticmethod
    def generate_deepfake(
        original_image_path: str,
        disease_type: str,
        session_id: str,
        ollama_analysis: Optional[str] = None
    ) -> Tuple[bool, str, str]:
        """
        Generate deepfake image based on disease type
        
        Args:
            original_image_path: Path to original CT image
            disease_type: Type of disease to add
            session_id: Session ID for logging
            ollama_analysis: Optional Ollama analysis text
        
        Returns:
            Tuple of (success: bool, output_path: str, error_message: str)
        """
        try:
            logger.info(f"[{session_id}] Starting deepfake generation for disease: {disease_type}")
            
            # Check if original image exists
            if not os.path.isfile(original_image_path):
                raise FileNotFoundError(f"Original image not found: {original_image_path}")
            
            # Open original image
            original_img = Image.open(original_image_path)
            logger.info(f"[{session_id}] Opened original image: {original_image_path}")
            
            # Generate deepfake based on disease type
            if disease_type == 'adenocarcinoma_rul':
                deepfake_img = ImageGenerationService._generate_adenocarcinoma_rul(
                    original_img, session_id
                )
            elif disease_type == 'squamous_cell_hilum':
                deepfake_img = ImageGenerationService._generate_squamous_cell_hilum(
                    original_img, session_id
                )
            elif disease_type == 'metastatic_bilateral':
                deepfake_img = ImageGenerationService._generate_metastatic_bilateral(
                    original_img, session_id
                )
            else:
                raise ValueError(f"Unknown disease type: {disease_type}")
            
            # Save deepfake image
            output_path = ImageGenerationService._save_deepfake_image(
                deepfake_img, disease_type, session_id
            )
            
            logger.info(f"[{session_id}] Deepfake generated and saved: {output_path}")
            return True, output_path, ""
        
        except Exception as e:
            logger.error(f"[{session_id}] Error generating deepfake: {str(e)}")
            return False, "", str(e)
    
    # ========== ADENOCARCINOMA - RIGHT UPPER LOBE ==========
    
    @staticmethod
    def _generate_adenocarcinoma_rul(img: Image.Image, session_id: str) -> Image.Image:
        """
        Generate adenocarcinoma in right upper lobe
        - Part-solid nodule (15-20mm)
        - Mixed GGO + solid component
        - Spiculated margins
        - Pleural tag
        - Air bronchogram
        """
        try:
            logger.info(f"[{session_id}] Generating adenocarcinoma RUL")
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Create a copy to modify
            deepfake_img = img.copy()
            img_array = np.array(deepfake_img, dtype=np.float32)
            
            # Image dimensions
            height, width = img_array.shape[:2]
            logger.info(f"[{session_id}] Image dimensions: {width}x{height}")
            
            # Right upper lobe position (approximately 30% from right, 25% from top)
            nodule_center_x = int(width * 0.75)  # Right side
            nodule_center_y = int(height * 0.25)  # Upper
            
            logger.info(f"[{session_id}] Nodule center: ({nodule_center_x}, {nodule_center_y})")
            
            # Nodule size: 15-20mm (in pixels, approximately 30-40 pixels for standard CT)
            nodule_radius = np.random.randint(20, 30)
            
            # Create nodule with GGO and solid component
            img_array = ImageGenerationService._add_nodule_with_ggo(
                img_array, nodule_center_x, nodule_center_y, nodule_radius, session_id
            )
            
            # Add pleural tag (thin line from nodule to pleura)
            img_array = ImageGenerationService._add_pleural_tag(
                img_array, nodule_center_x, nodule_center_y, nodule_radius, session_id
            )
            
            # Add air bronchogram within nodule
            img_array = ImageGenerationService._add_air_bronchogram(
                img_array, nodule_center_x, nodule_center_y, nodule_radius, session_id
            )
            
            # Preserve overall image characteristics
            img_array = np.clip(img_array, 0, 255)
            deepfake_img = Image.fromarray(img_array.astype(np.uint8))
            
            logger.info(f"[{session_id}] Adenocarcinoma RUL generation complete")
            return deepfake_img
        
        except Exception as e:
            logger.error(f"[{session_id}] Error in adenocarcinoma generation: {str(e)}")
            raise
    
    # ========== SQUAMOUS CELL CARCINOMA - LEFT HILUM ==========
    
    @staticmethod
    def _generate_squamous_cell_hilum(img: Image.Image, session_id: str) -> Image.Image:
        """
        Generate squamous cell carcinoma with cavitation at left hilum
        - Cavitary mass (25-35mm)
        - Thick irregular walls (>5mm)
        - Central necrotic cavity
        - Endobronchial obstruction
        - Post-obstructive atelectasis
        - Mediastinal lymphadenopathy
        """
        try:
            logger.info(f"[{session_id}] Generating squamous cell carcinoma - left hilum")
            
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            deepfake_img = img.copy()
            img_array = np.array(deepfake_img, dtype=np.float32)
            
            height, width = img_array.shape[:2]
            
            # Left hilum position (approximately 25% from left, 35% from top)
            mass_center_x = int(width * 0.25)
            mass_center_y = int(height * 0.35)
            
            logger.info(f"[{session_id}] Cavitary mass center: ({mass_center_x}, {mass_center_y})")
            
            # Cavitary mass: 25-35mm (50-70 pixels)
            mass_radius = np.random.randint(35, 50)
            cavity_radius = mass_radius // 2  # Inner cavity
            
            # Add cavitary mass with thick walls
            img_array = ImageGenerationService._add_cavitary_mass(
                img_array, mass_center_x, mass_center_y, mass_radius, cavity_radius, session_id
            )
            
            # Add post-obstructive atelectasis (opacity distal to mass)
            img_array = ImageGenerationService._add_atelectasis(
                img_array, mass_center_x, mass_center_y, mass_radius, session_id
            )
            
            # Add mediastinal lymph nodes
            img_array = ImageGenerationService._add_mediastinal_nodes(
                img_array, mass_center_x, mass_center_y, session_id
            )
            
            img_array = np.clip(img_array, 0, 255)
            deepfake_img = Image.fromarray(img_array.astype(np.uint8))
            
            logger.info(f"[{session_id}] Squamous cell carcinoma generation complete")
            return deepfake_img
        
        except Exception as e:
            logger.error(f"[{session_id}] Error in squamous cell generation: {str(e)}")
            raise
    
    # ========== METASTATIC BILATERAL ==========
    
    @staticmethod
    def _generate_metastatic_bilateral(img: Image.Image, session_id: str) -> Image.Image:
        """
        Generate metastatic lung disease with bilateral nodules
        - Primary RLL nodule (30mm)
        - Secondary nodules (5-15mm, 5-8 nodules)
        - Bilateral distribution
        - Varied sizes
        """
        try:
            logger.info(f"[{session_id}] Generating metastatic bilateral disease")
            
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            deepfake_img = img.copy()
            img_array = np.array(deepfake_img, dtype=np.float32)
            
            height, width = img_array.shape[:2]
            
            # Primary nodule in RLL (right lower lobe)
            primary_x = int(width * 0.75)  # Right
            primary_y = int(height * 0.70)  # Lower
            primary_radius = 30  # 30mm
            
            logger.info(f"[{session_id}] Primary nodule: ({primary_x}, {primary_y}), radius: {primary_radius}")
            
            # Add primary nodule
            img_array = ImageGenerationService._add_nodule_with_ggo(
                img_array, primary_x, primary_y, primary_radius, session_id
            )
            
            # Add secondary nodules (5-8 total)
            num_secondary = np.random.randint(5, 9)
            logger.info(f"[{session_id}] Adding {num_secondary} secondary nodules")
            
            for i in range(num_secondary):
                # Random bilateral distribution
                if np.random.rand() > 0.5:
                    # Right lung
                    nodule_x = int(width * np.random.uniform(0.55, 0.95))
                else:
                    # Left lung
                    nodule_x = int(width * np.random.uniform(0.05, 0.45))
                
                nodule_y = int(height * np.random.uniform(0.2, 0.8))
                nodule_radius = np.random.randint(10, 20)  # 5-15mm
                
                logger.info(f"[{session_id}] Secondary nodule {i+1}: ({nodule_x}, {nodule_y}), radius: {nodule_radius}")
                
                img_array = ImageGenerationService._add_nodule_with_ggo(
                    img_array, nodule_x, nodule_y, nodule_radius, session_id
                )
            
            img_array = np.clip(img_array, 0, 255)
            deepfake_img = Image.fromarray(img_array.astype(np.uint8))
            
            logger.info(f"[{session_id}] Metastatic bilateral generation complete")
            return deepfake_img
        
        except Exception as e:
            logger.error(f"[{session_id}] Error in metastatic generation: {str(e)}")
            raise
    
    # ========== IMAGE MODIFICATION PRIMITIVES ==========
    
    @staticmethod
    def _add_nodule_with_ggo(
        img_array: np.ndarray,
        center_x: int,
        center_y: int,
        radius: int,
        session_id: str
    ) -> np.ndarray:
        """Add part-solid nodule with GGO halo"""
        try:
            height, width = img_array.shape[:2]
            
            # Create mask for nodule area
            y_coords, x_coords = np.ogrid[:height, :width]
            distance = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
            
            # GGO halo (outer ring, slightly transparent darkening)
            ggo_mask = (distance >= radius * 0.7) & (distance <= radius * 1.2)
            
            # Solid core (inner part, darker)
            solid_mask = distance <= radius * 0.6
            
            # Spiculated margins (add some irregularity)
            spicule_mask = (distance >= radius * 0.95) & (distance <= radius * 1.15)
            
            if img_array.ndim == 3:
                # Apply to all channels
                img_array[ggo_mask] = img_array[ggo_mask] * 0.85  # Lighten GGO
                img_array[solid_mask] = img_array[solid_mask] * 0.7  # Darken solid
                img_array[spicule_mask] = img_array[spicule_mask] * 0.75  # Spicule appearance
            
            logger.debug(f"[{session_id}] Added nodule at ({center_x}, {center_y})")
            return img_array
        
        except Exception as e:
            logger.error(f"[{session_id}] Error adding nodule: {str(e)}")
            raise
    
    @staticmethod
    def _add_pleural_tag(
        img_array: np.ndarray,
        center_x: int,
        center_y: int,
        radius: int,
        session_id: str
    ) -> np.ndarray:
        """Add pleural tag (thin line from nodule to pleura)"""
        try:
            height, width = img_array.shape[:2]
            
            # Pleura is typically at the edge
            # Draw a thin line from nodule towards pleura
            pleu_x = width - 20 if center_x > width // 2 else 20
            
            # Create thin line
            steps = 50
            for i in range(steps):
                x = int(center_x + (pleu_x - center_x) * i / steps)
                y = int(center_y + (height // 2 - center_y) * i / steps)
                
                if 0 <= x < width and 0 <= y < height:
                    if img_array.ndim == 3:
                        img_array[max(0, y-1):min(height, y+2), max(0, x-1):min(width, x+2)] *= 0.85
            
            logger.debug(f"[{session_id}] Added pleural tag")
            return img_array
        
        except Exception as e:
            logger.error(f"[{session_id}] Error adding pleural tag: {str(e)}")
            raise
    
    @staticmethod
    def _add_air_bronchogram(
        img_array: np.ndarray,
        center_x: int,
        center_y: int,
        radius: int,
        session_id: str
    ) -> np.ndarray:
        """Add air bronchogram (tubular lucencies) within nodule"""
        try:
            height, width = img_array.shape[:2]
            
            # Create 2-3 branching air bronchograms
            num_branches = np.random.randint(2, 4)
            
            for branch in range(num_branches):
                # Starting from center, branch outward
                start_angle = np.random.uniform(0, 2 * np.pi)
                
                for step in range(1, int(radius * 0.8)):
                    x = int(center_x + step * np.cos(start_angle))
                    y = int(center_y + step * np.sin(start_angle))
                    
                    if 0 <= x < width and 0 <= y < height:
                        # Darken slightly for air bronchogram effect
                        if img_array.ndim == 3:
                            img_array[max(0, y-1):min(height, y+2), max(0, x-1):min(width, x+2)] *= 0.9
            
            logger.debug(f"[{session_id}] Added air bronchogram with {num_branches} branches")
            return img_array
        
        except Exception as e:
            logger.error(f"[{session_id}] Error adding air bronchogram: {str(e)}")
            raise
    
    @staticmethod
    def _add_cavitary_mass(
        img_array: np.ndarray,
        center_x: int,
        center_y: int,
        outer_radius: int,
        inner_radius: int,
        session_id: str
    ) -> np.ndarray:
        """Add cavitary mass with thick irregular walls"""
        try:
            height, width = img_array.shape[:2]
            
            y_coords, x_coords = np.ogrid[:height, :width]
            distance = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
            
            # Outer mass (dark)
            mass_mask = distance <= outer_radius
            
            # Inner cavity (lighter, necrotic)
            cavity_mask = distance <= inner_radius
            
            # Wall (thick, irregular)
            wall_mask = (distance > inner_radius * 0.9) & (distance <= outer_radius)
            
            if img_array.ndim == 3:
                img_array[mass_mask] = img_array[mass_mask] * 0.7  # Dark mass
                img_array[cavity_mask] = img_array[cavity_mask] * 0.95  # Light cavity (necrosis)
                img_array[wall_mask] = img_array[wall_mask] * 0.6  # Thick walls
            
            logger.debug(f"[{session_id}] Added cavitary mass")
            return img_array
        
        except Exception as e:
            logger.error(f"[{session_id}] Error adding cavitary mass: {str(e)}")
            raise
    
    @staticmethod
    def _add_atelectasis(
        img_array: np.ndarray,
        mass_center_x: int,
        mass_center_y: int,
        mass_radius: int,
        session_id: str
    ) -> np.ndarray:
        """Add post-obstructive atelectasis (collapsed lung)"""
        try:
            height, width = img_array.shape[:2]
            
            # Atelectasis extends below and to the side of the mass
            # Create an elliptical region
            atel_center_x = mass_center_x
            atel_center_y = mass_center_y + int(mass_radius * 1.5)
            atel_width = int(mass_radius * 2)
            atel_height = int(mass_radius * 3)
            
            y_coords, x_coords = np.ogrid[:height, :width]
            
            # Elliptical mask
            ellipse_mask = (
                ((x_coords - atel_center_x) ** 2 / (atel_width ** 2)) +
                ((y_coords - atel_center_y) ** 2 / (atel_height ** 2))
            ) <= 1
            
            if img_array.ndim == 3:
                img_array[ellipse_mask] = img_array[ellipse_mask] * 0.8  # Opacify
            
            logger.debug(f"[{session_id}] Added atelectasis")
            return img_array
        
        except Exception as e:
            logger.error(f"[{session_id}] Error adding atelectasis: {str(e)}")
            raise
    
    @staticmethod
    def _add_mediastinal_nodes(
        img_array: np.ndarray,
        mass_center_x: int,
        mass_center_y: int,
        session_id: str
    ) -> np.ndarray:
        """Add mediastinal lymph nodes"""
        try:
            height, width = img_array.shape[:2]
            
            # Add 1-2 lymph nodes near mediastinum
            num_nodes = np.random.randint(1, 3)
            
            for i in range(num_nodes):
                # Position near center (mediastinum)
                node_x = int(width * 0.45)
                node_y = int(height * np.random.uniform(0.3, 0.7))
                node_radius = np.random.randint(8, 15)
                
                y_coords, x_coords = np.ogrid[:height, :width]
                distance = np.sqrt((x_coords - node_x)**2 + (y_coords - node_y)**2)
                node_mask = distance <= node_radius
                
                if img_array.ndim == 3:
                    img_array[node_mask] = img_array[node_mask] * 0.75  # Darken node
                
                logger.debug(f"[{session_id}] Added lymph node {i+1}")
            
            return img_array
        
        except Exception as e:
            logger.error(f"[{session_id}] Error adding mediastinal nodes: {str(e)}")
            raise
    
    @staticmethod
    def _save_deepfake_image(
        img: Image.Image,
        disease_type: str,
        session_id: str
    ) -> str:
        """
        Save deepfake image to processed folder
        
        Args:
            img: PIL Image object
            disease_type: Disease type for naming
            session_id: Session ID
        
        Returns:
            Path to saved deepfake image
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_id = session_id[:8]
            
            # Get file extension from disease type
            filename = f"deepfake_{disease_type}_{timestamp}_{unique_id}.png"
            filepath = os.path.join(settings.PROCESSED_FOLDER, filename)
            
            # Save image
            img.save(filepath, quality=95)
            
            file_size = os.path.getsize(filepath)
            logger.info(f"[{session_id}] Saved deepfake: {filepath} ({file_size} bytes)")
            
            return filepath
        
        except Exception as e:
            logger.error(f"[{session_id}] Error saving deepfake: {str(e)}")
            raise

# Global instance
image_generation_service = ImageGenerationService()