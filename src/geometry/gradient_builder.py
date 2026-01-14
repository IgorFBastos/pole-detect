import os
import cv2
import rasterio
import numpy as np
import geopandas as gpd

from rasterio import features
from rasterio.transform import from_bounds

# Nossos módulos
from src.config.settings import GradientConfig
from src.utils.logger import setup_logger
from src.utils.file_io import File_io


logger = setup_logger(__name__)

class GradientBuilder:
    """
    Transforma os vetores (Polígono + Linha) em uma Matriz de Probabilidade, representando a distância
    gradual do centro do poste até suas bordas, criando um gradiente com um intervalo definido.
    """
    
    def __init__(self, config: GradientConfig):
        self.config = config
    
    
    
    def build_gradient(self, tif_path: str, poly_path: str, line_path: str, output_path: str) -> str:
        
        filename = File_io.get_filename_without_extension(tif_path)
        
        try:
            # 1. Configurar Ambiente Geo (Reduzir resolução)
            # transform_matrix contém o tamanho do pixel, vital para nosso cálculo
            shape, transform, crs = self._setup_geo_environment(tif_path)
            pixel_size_meters = transform[0]
            
            # 2. Carregar Polígono e Linha e Reprojetar se necessário
            gdf_poly, gdf_line = self._load_vectors(poly_path, line_path, crs)
            
            # 3. Rasterizar Polígono e Linha
            mask_poly = self._rasterize(gdf_poly, shape, transform)
            mask_line = self._rasterize(gdf_line, shape, transform)
            
            # 4. Calcular Distâncias
            prob_map = self._calculate_probability(mask_poly, mask_line, pixel_size_meters)
            
            # 5. Salvar Resultados
            output_npz = self._save_artifacts(output_path, filename, prob_map, transform, crs)
            
            return output_npz
            
        
        except Exception as e:
            logger.error(f"Erro ao construir o gradiente para {filename}: {e}")
            raise e
    
    
    def _setup_geo_environment(self, tif_path: str):
        """
        Reduz a resolução do raster para acelerar o processamento.
        Retorna a nova forma, matriz de transformação e CRS.
        """
        with rasterio.open(tif_path) as src:
            scale = 1.0
            max_dim = max(src.width, src.height)
            
            if max_dim > self.config.max_dimension:
                scale = self.config.max_dimension / max_dim
            
            new_width = int(src.width * scale)
            new_height = int(src.height * scale)

            transform = from_bounds(
                src.bounds.left, src.bounds.bottom, 
                src.bounds.right, src.bounds.top, 
                new_width, new_height
            )
            
            # Shape no formato (Altura, Largura)
            shape = (new_height, new_width)
            return shape, transform, src.crs
    
    
    def _load_vectors(self, poly_path: str, line_path: str, target_crs):
        
        try:
            gdf_poly = gpd.read_file(poly_path)
            gdf_line = gpd.read_file(line_path)

            if gdf_poly.empty or gdf_line.empty:
                raise ValueError("Arquivos vetoriais vazios.")
            
            if gdf_poly.crs is None: gdf_poly.set_crs(epsg=4326, inplace=True)
            if gdf_line.crs is None: gdf_line.set_crs(epsg=4326, inplace=True)
            
            # Reprojeta se necessário
            if gdf_poly.crs != target_crs: gdf_poly = gdf_poly.to_crs(target_crs)
            if gdf_line.crs != target_crs: gdf_line = gdf_line.to_crs(target_crs)
            
            return gdf_poly, gdf_line

        except Exception as e:
            raise ValueError(f"Erro ao ler vetores: {e}")
        
        
    def _rasterize(self, gdf, shape, transform):
        """
        Rasteriza um GeoDataFrame em uma máscara binária.
        """
        geometries = [(geom, 1) for geom in gdf.geometry]
        mask = features.rasterize(
            shapes=geometries,
            out_shape=shape,
            transform=transform,
            fill=0,
            all_touched=True,
            dtype=np.uint8
        )
        return mask
    
    
    def _calculate_probability(self, mask_poly, mask_line, pixel_size):
        """
        Calcula o mapa de probabilidade baseado nas distâncias do centro da linha ao polígono.
        """
       # A. Conversão Metros -> Pixels
        # Ex: "Quero que o gradiente morra em 50 metros".
        # Se 1 pixel = 0.5m, então o limite são 100 pixels.
        limit_px = self.config.influence_range / pixel_size
        
        # B. Distance Transform (Distância de cada pixel até a linha central)
        # Invertemos a linha (0 vira 255) porque a função calcula distância até o ZERO.
        line_inv = cv2.bitwise_not(mask_line * 255)
        dist_matrix = cv2.distanceTransform(line_inv, cv2.DIST_L2, 5)
        
        # C. Mascarar (Zerar distâncias fora do polígono)
        dist_inside = dist_matrix * mask_poly
        
        # D. Normalização Absoluta
        # Fórmula: Fator = 1.0 - (DistânciaAtual / DistânciaLimite)
        # Perto da linha (dist=0) -> Fator 1.0
        # No limite (dist=50m) -> Fator 0.0
        normalized_factor = 1.0 - (dist_inside / limit_px)
        
        # Clip: Se estiver a 60m, o fator daria negativo. Travamos em 0.
        normalized_factor = np.clip(normalized_factor, 0.0, 1.0)
        
        # E. Interpolação Linear (Lerp)
        # Transforma o fator 0-1 nos valores configurados (ex: 0.1 a 0.9)
        delta = self.config.center_value - self.config.border_value
        prob_map = self.config.border_value + (normalized_factor * delta)
        
        # F. Limpeza Final
        # Garante que fora do polígono é ZERO absoluto (fundo preto)
        prob_map = prob_map * mask_poly
        
        return prob_map.astype(np.float32)
    
    
    def _save_artifacts(self, output_dir, filename, prob_map, transform, crs):
        """Salva o .npz e gera o PNG visualmente usando OpenCV."""
        
        # 1. Salvar Metadados (.npz)
        npz_path = os.path.join(output_dir, f"{filename}_gradient.npz")
        File_io.save_numpy_data(
            npz_path,
            data=prob_map,
            transform=transform,
            crs=str(crs),
            # Salvamos as configs usadas para rastreabilidade futura
            config_used=np.array([self.config.border_value, self.config.center_value, self.config.influence_range])
        )

        # 2. Salvar Visualização (.png) - SUA LÓGICA AQUI
        png_path = os.path.join(output_dir, f"{filename}_gradient_visual.png")
        
        # Calcula o intervalo (range)
        range_span = self.config.center_value - self.config.border_value
        if range_span == 0: 
            range_span = 1 
        
        # Normaliza para 0-1 para criar a imagem
        vis_norm = (prob_map - self.config.border_value) / range_span
        vis_norm = np.clip(vis_norm, 0, 1)
        
        # Converte para 8-bit (imagem)
        img_vis = (vis_norm * 255).astype(np.uint8)
        
        # Aplica o mapa de calor (JET = Azul no frio, Vermelho no quente)
        heatmap = cv2.applyColorMap(img_vis, cv2.COLORMAP_JET)
        
        # Força o fundo (onde prob é 0 absoluto) a ser Preto
        heatmap[prob_map == 0] = [0, 0, 0]
        
        cv2.imwrite(png_path, heatmap)

        return npz_path