import os
import cv2
import json
import rasterio
import numpy as np
import geopandas as gpd

from rasterio.features import shapes
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from shapely.geometry import shape, MultiPolygon, mapping
from shapely.ops import unary_union

# Imports do nosso projeto
from src.config.settings import GeometryConfig
from src.utils.logger import setup_logger
from src.utils.file_io import File_io 

logger = setup_logger(__name__)

class PolygonGenerator:
    """
    Responsável por converter a área válida de um ortomosaico (Raster)
    em um polígono vetorial (GeoJSON), usando a máscara de transparência (Alpha Channel).
    """
    
    def __init__(self, config: GeometryConfig):
        self.config = config
        
    def generate_polygon(self, tif_path: str, output_dir: str) -> str:
        """
        Pipeline: Ler Máscara (Alpha) -> Vetorizar -> Limpar -> Simplificar -> Salvar.
        """
        filename = File_io.get_filename_without_extension(tif_path)
        output_path = os.path.join(output_dir, f"{filename}_polygon.geojson")
        
        try:
            # 1. Gerar Máscara Binária (Baseada na Transparência/Nodata)
            # Isso é muito mais preciso que o OpenCV para definir bordas do TIF
            mask, transform, crs = self._create_binary_mask(tif_path, debug_name=filename, debug_dir=output_dir)

            # 2. Vetorizar (Raster -> Shapes)
            raw_geometries = self._vectorize_mask(mask, transform)
            
            if not raw_geometries:
                raise ValueError(f"Nenhuma geometria válida encontrada no arquivo: {filename}")

            # 3. Limpeza Topológica (União e Remoção de Ilhas)
            clean_polygon = self._clean_and_unify(raw_geometries)

            # 4. Suavização (Douglas-Peucker)
            # Remove o serrilhado dos pixels
            smoothed_polygon = clean_polygon.simplify(self.config.smoothing_factor, preserve_topology=True)

            # 5. Salvar como GeoJSON
            self._save_to_geojson(smoothed_polygon, output_path, crs)
            
            return output_path

        except Exception as e:
            logger.error(f"Falha ao processar polígono: {e}")
            raise RuntimeError(f"Erro no PolygonGenerator para {filename}") from e

    def _create_binary_mask(self, tif_path: str, debug_name: str = None, debug_dir: str = None):
        """
        Lê o canal Alpha ou Nodata do TIF e retorna uma máscara (0=Vazio, 255=Dados).
        """
        with rasterio.open(tif_path) as src:
            # Cálculo de Redução (Downsampling) para economizar RAM
            scale = 1.0
            max_dim = max(src.width, src.height)
            
            if max_dim > self.config.max_dimension:
                scale = self.config.max_dimension / max_dim
            
            new_width = int(src.width * scale)
            new_height = int(src.height * scale)
            
            # --- O SEGREDO ESTÁ AQUI (dataset_mask) ---
            # Ele identifica automaticamente onde tem dados válidos.
            # out_shape faz a redução de tamanho durante a leitura.
            mask = src.dataset_mask(
                out_shape=(new_height, new_width),
                resampling=Resampling.nearest
            )
            
            # Recalcular a matriz de geolocalização para o novo tamanho pequeno
            transform = from_bounds(
                src.bounds.left, src.bounds.bottom, 
                src.bounds.right, src.bounds.top, 
                new_width, new_height
            )
            
            # Debug: Salvar a máscara para conferência visual
            if debug_name and debug_dir:
                debug_img_path = os.path.join(debug_dir, f"{debug_name}_mask_debug.png")
                cv2.imwrite(debug_img_path, mask) # mask já é 0 e 255
            
            return mask, transform, src.crs

    def _vectorize_mask(self, mask, transform):
        """
        Usa rasterio.features.shapes para transformar pixels brancos em polígonos.
        """
        geometries = []
        # shapes retorna pares (geometria, valor). Só queremos onde valor != 0 (ou seja, 255)
        for geom_json, value in shapes(mask, mask=mask, transform=transform):
            if value != 0:
                geometries.append(shape(geom_json))
        return geometries

    def _clean_and_unify(self, geometries):
        """
        Junta todos os pedaços e pega apenas o maior (ignora ruídos pequenos soltos).
        """
        # Une tudo numa geometria só
        unified = unary_union(geometries)
        
        # Se virou um MultiPolígono (várias ilhas), pega a maior ilha
        if isinstance(unified, MultiPolygon):
            return max(unified.geoms, key=lambda p: p.area)
        
        return unified

    def _save_to_geojson(self, polygon, output_path, crs):
        """
        Salva usando GeoPandas mantendo o CRS original.
        """
        gdf = gpd.GeoDataFrame(index=[0], crs=crs, geometry=[polygon])
        gdf.to_file(output_path, driver="GeoJSON")