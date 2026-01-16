import os
import cv2
import rasterio
import numpy as np
import geopandas as gpd
import math

from tqdm import tqdm
from rasterio import features, windows
from rasterio.enums import Resampling

# Nossos módulos
from src.config.settings import GradientConfig
from src.utils.logger import setup_logger
from src.utils.file_io import File_io

logger = setup_logger(__name__)

class GradientBuilder:
    
    def __init__(self, config: GradientConfig):
        self.config = config
    
    def build_gradient(self, tif_path: str, poly_path: str, line_path: str, output_path: str) -> str:
        
        filename = File_io.get_filename_without_extension(tif_path)
        output_tif = os.path.join(output_path, f"{filename}_fullres_perfect.tif")
        
        TILE_SIZE = 1024 
        
        try:
            with rasterio.open(tif_path) as src:
                crs = src.crs
                transform = src.transform
                profile = src.profile.copy()
                
                # Tamanho do pixel em metros (ex: 0.03)
                pixel_res_meters = transform[0]
                
                # --- CÁLCULO AUTOMÁTICO DO PADDING ---
                # Precisamos olhar, no mínimo, a distância da influência.
                # Se influence_range = 50m e pixel = 0.03m -> precisamos de ~1666 pixels de padding.
                required_padding_px = int(self.config.influence_range / pixel_res_meters)
                
                # Adicionamos uma margem de segurança de 10%
                PADDING = int(required_padding_px * 1.1)
                
                logger.info(f"Resolução: {pixel_res_meters:.4f}m/px | Influence: {self.config.influence_range}m")
                logger.info(f"Padding calculado automaticamente: {PADDING} pixels")
                
                logger.info("Carregando vetores...")
                gdf_poly, gdf_line = self._load_vectors(poly_path, line_path, crs)
                
                _ = gdf_poly.cx[0:0, 0:0]
                _ = gdf_line.cx[0:0, 0:0]
                
                profile.update(
                    dtype=rasterio.uint8,
                    count=1,
                    nodata=0,
                    compress='lzw', 
                    bigtiff='YES',
                    tiled=True,
                    blockxsize=TILE_SIZE,
                    blockysize=TILE_SIZE
                )
                
                windows_list = []
                for row in range(0, src.height, TILE_SIZE):
                    height = min(TILE_SIZE, src.height - row)
                    for col in range(0, src.width, TILE_SIZE):
                        width = min(TILE_SIZE, src.width - col)
                        windows_list.append(windows.Window(col, row, width, height))
                
                with rasterio.open(output_tif, 'w', **profile) as dst:
                    
                    logger.info(f"Processando {len(windows_list)} tiles (Full Res + Padding)...")
                    
                    for window in tqdm(windows_list, desc="Processando", unit="tile"):
                        
                        # 1. Janela Expandida
                        padded_window = windows.Window(
                            window.col_off - PADDING,
                            window.row_off - PADDING,
                            window.width + (PADDING * 2),
                            window.height + (PADDING * 2)
                        )
                        
                        padded_transform = windows.transform(padded_window, transform)
                        padded_bounds = windows.bounds(padded_window, transform)
                        
                        # 2. Busca Vetores na área expandida
                        xmin, ymin, xmax, ymax = padded_bounds
                        local_poly = gdf_poly.cx[xmin:xmax, ymin:ymax]
                        local_line = gdf_line.cx[xmin:xmax, ymin:ymax]
                        
                        if local_poly.empty:
                            continue

                        padded_shape = (int(padded_window.height), int(padded_window.width))
                        
                        # 3. Rasteriza Expandido
                        mask_poly = self._rasterize(local_poly, padded_shape, padded_transform)
                        if not np.any(mask_poly): continue
                            
                        mask_line = self._rasterize(local_line, padded_shape, padded_transform)
                        
                        # 4. Cálculo Métrico (na resolução original)
                        pixel_size = padded_transform[0] 
                        prob_map_padded = self._calculate_metric_probability(
                            mask_poly, 
                            mask_line, 
                            pixel_size
                        )
                        
                        # 5. CROP (Recorte Cirúrgico)
                        start_row = PADDING
                        end_row = PADDING + int(window.height)
                        start_col = PADDING
                        end_col = PADDING + int(window.width)
                        
                        prob_map_final = prob_map_padded[start_row:end_row, start_col:end_col]
                        
                        # Segurança contra erros de dimensão na borda da imagem
                        if prob_map_final.shape != (window.height, window.width):
                            h, w = prob_map_final.shape
                            dst.write(prob_map_final, 1, window=windows.Window(window.col_off, window.row_off, w, h))
                        else:
                            dst.write(prob_map_final, 1, window=window)

                    logger.info("Gerando Pirâmides...")
                    overviews = [2, 4, 8, 16, 32, 64]
                    dst.build_overviews(overviews, Resampling.average)
                    dst.update_tags(ns='rio_overview', resampling='average')
                        
            logger.info(f"Sucesso! Arquivo Full Res salvo: {output_tif}")           
            return output_tif
            
        except Exception as e:
            logger.error(f"Erro Fatal: {e}")
            raise e
    
    # --- MÉTODOS AUXILIARES ---
    
    def _calculate_metric_probability(self, mask_poly, mask_line, pixel_size):
        # A. Distance Transform
        line_inv = cv2.bitwise_not(mask_line * 255)
        dist_pixels = cv2.distanceTransform(line_inv, cv2.DIST_L2, 5)
        
        # B. Converte para Metros (Aqui está a suavidade)
        dist_meters = dist_pixels * pixel_size
        
        # C. Normaliza pelo Alcance Configurado
        range_limit = self.config.influence_range
        if range_limit == 0: range_limit = 0.001
            
        factor = 1.0 - (dist_meters / range_limit)
        factor = np.clip(factor, 0.0, 1.0)
        
        # D. Ajuste de Intensidade
        delta = self.config.center_value - self.config.border_value
        prob_float = self.config.border_value + (factor * delta)
        
        # E. Máscara e Conversão Uint8
        prob_float = prob_float * mask_poly
        return (prob_float * 255).astype(np.uint8)

    def _load_vectors(self, poly_path, line_path, target_crs):
        try:
            gdf_poly = gpd.read_file(poly_path)
            gdf_line = gpd.read_file(line_path)
            if gdf_poly.empty or gdf_line.empty: raise ValueError("Vetores vazios")
            if gdf_poly.crs is None: gdf_poly.set_crs(epsg=4326, inplace=True)
            if gdf_line.crs is None: gdf_line.set_crs(epsg=4326, inplace=True)
            if gdf_poly.crs != target_crs: gdf_poly = gdf_poly.to_crs(target_crs)
            if gdf_line.crs != target_crs: gdf_line = gdf_line.to_crs(target_crs)
            return gdf_poly, gdf_line
        except Exception as e: raise ValueError(f"Erro vetor: {e}")

    def _rasterize(self, gdf, shape, transform):
        if gdf.empty: return np.zeros(shape, dtype=np.uint8)
        geometries = [(geom, 1) for geom in gdf.geometry]
        mask = features.rasterize(shapes=geometries, out_shape=shape, transform=transform, fill=0, all_touched=True, dtype=np.uint8)
        return mask