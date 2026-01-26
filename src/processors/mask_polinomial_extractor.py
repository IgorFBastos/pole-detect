import os
import cv2
import numpy as np
import rasterio
import rasterio.windows
from rasterio.enums import Resampling
from tqdm import tqdm
from src.utils.logger import setup_logger
from src.config.settings import MASK_POLINOMIAL_EXTRACTOR_CONFIG

logger = setup_logger(__name__)

class MaskPolinomialExtractor:
    
    def __init__(self):
        self.FILENAME = "odm_orthophoto_mask.tif"

    def generate_mask(self, input_tif_path: str, output_dir: str):
        """
        Gera máscara de candidatos.
        Estratégia: Isolar postes dos fios para permitir a filtragem por área individual.
        """
        output_tif_path = os.path.join(output_dir, self.FILENAME)


        # logger.info(f"Threshold: < {MASK_POLINOMIAL_EXTRACTOR_CONFIG.threshold} (Escuros)")
        # logger.info(f"Filtro Área: {MASK_POLINOMIAL_EXTRACTOR_CONFIG.min_area_m2} a {MASK_POLINOMIAL_EXTRACTOR_CONFIG.max_area_m2} m²")
        
        with rasterio.open(input_tif_path) as src:
            profile = src.profile.copy()
            
            profile.update(
                dtype=rasterio.uint8,
                count=1,
                nodata=255,       # Fundo Transparente (Branco)
                compress=None,    # Sem compressão para velocidade máxima na escrita
                tiled=True,       
                blockxsize=1024,   
                blockysize=1024,
                BIGTIFF='YES'
            )
            
            transform = src.transform
            pixel_area_m2 = abs(transform[0] * transform[4])
            
            windows = [window for ij, window in src.block_windows()]
            
            with rasterio.open(output_tif_path, 'w', **profile) as dst:
                
                for window in tqdm(windows, desc="Processando"):
                    img_window = src.read(1, window=window)
                    
                    if img_window.max() == 0:
                        continue

                    if img_window.dtype != np.uint8:
                        img_window = img_window.astype(np.uint8)
                    
                    # 1. Binarização (Threshold Invertido)
                    # Poste/Fio (Escuro) -> 255 (Objeto Branco para o OpenCV processar)
                    # Fundo (Claro) -> 0 (Preto)
                    # Usamos THRESH_BINARY_INV aqui para o objeto ser BRANCO (necessário para morfologia)
                    _, binary = cv2.threshold(img_window, MASK_POLINOMIAL_EXTRACTOR_CONFIG.threshold, 255, cv2.THRESH_BINARY_INV)
                    
                    # 2. Separação Cirúrgica (Morfologia)
                    # O Kernel (3,3) vai "comer" linhas finas. O poste (que é uma bola gorda) sobra.
                    # Isso desconecta o poste do fio, permitindo medir a área só do poste.
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                    binary_isolated = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
                    
                    # 3. Análise de Área
                    contours, _ = cv2.findContours(binary_isolated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    # Tela Final: Começa toda BRANCA (255) = Fundo Transparente
                    # Vamos pintar de PRETO (0) apenas os postes aprovados
                    final_mask = np.ones_like(img_window) * 255
                    
                    
                    for cnt in contours:
                        area_px = cv2.contourArea(cnt)
                        area_m2 = area_px * pixel_area_m2
                        
                        # Filtro de Área
                        if not (MASK_POLINOMIAL_EXTRACTOR_CONFIG.min_area_m2 <= area_m2 <= MASK_POLINOMIAL_EXTRACTOR_CONFIG.max_area_m2):
                            continue
                        
                        
                        
                        # Desenha o poste aprovado como PRETO (0)
                        cv2.drawContours(final_mask, [cnt], -1, 0, thickness=cv2.FILLED)
                    
                    dst.write(final_mask, 1, window=window)
                
                dst.build_overviews([2, 4, 8, 16, 32], Resampling.nearest)
                dst.update_tags(ns='rio_overview', resampling='nearest')
                
                
        return output_tif_path

