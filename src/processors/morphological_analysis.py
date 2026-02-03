import os
import math
import numpy as np
import rasterio
import rasterio.features
import rasterio.windows
import geopandas as gpd
from shapely.geometry import shape, Polygon
from tqdm import tqdm
from typing import Dict, Optional, Tuple, List

from src.utils.logger import setup_logger
from src.config.settings import MORPHOLOGICAL_ANALYSIS_CONFIG

logger = setup_logger(__name__)


class MorphologicalAnalysis:
    def __init__(self):
        """
        Responsável por transformar a máscara binária de postes em vetores (Polígonos),
        aplicar limpeza de ruído, análise morfológica (Retângulo Rotacionado) e
        calcular scores de probabilidade.
        """

        # Confugurações de parametros da análise
        self.config = MORPHOLOGICAL_ANALYSIS_CONFIG
        # Nome do arquivo de saída
        self.output_filename = self.config.filename_output

    def process(self, mask_path: str, output_dir: str):
        """
        Método principal que orquestra a leitura, processamento e salvamento.
        """

        # Caminho completo do arquivo de saída
        output_path = os.path.join(output_dir, self.output_filename)

        # Lista para armazenar os dados dos candidatos aprovados
        candidates_data = []

        try:
            with rasterio.open(mask_path) as src:
                # Pega o CRS do raster para usar no GeoDataFrame
                crs = src.crs

                # Itera sobre janelas do raster para processar em blocos
                widows = [window for ij, window in src.block_windows()]

                # Loop principal de processamento
                for window in tqdm(widows):

                    # Extrai polígonos da janela atual
                    polygons = self._extract_polygons_from_window(src, window)

                    if not polygons:
                        continue

                    # Analisa cada polígono extraído
                    for poly in polygons:

                        # Aplica análise morfológica e filtros
                        candidate_info = self._analyze_polygon(poly)

                        if candidate_info:
                            candidates_data.append(candidate_info)

            # 3. Salvamento Final
            self._save_results(candidates_data, crs, output_path)

            return output_path

        except Exception as e:
            raise e

    def _extract_polygons_from_window(
        self, src: rasterio.DatasetReader, window: rasterio.windows.Window
    ) -> List[Polygon]:
        """
        Lê uma janela do raster e retorna lista de geometrias Shapely brutas.
        Filtra apenas pixels pretos (valor 0).
        """

        # Pego os dados da janela
        mask_data = src.read(1, window=window)

        # Verifico se há algum pixel preto (alvo de interesse)
        if not np.any(mask_data == 0):
            return []

        # Tranformada para coordenadas reais (UTM) para referência espacial da janela e poligonos
        window_transform = src.window_transform(window)

        # Percorre a matriz e desenha contornos onde a condição 'mask' for verdadeira.
        # A condição é (mask_data == 0), ou seja, onde temos POSTES
        raw_shapes = rasterio.features.shapes(
            mask_data, mask=(mask_data == 0), transform=window_transform
        )

        polygons = []

        # O gerador retorna pares (geometria, valor_do_pixel).
        for geom, value in raw_shapes:
            if value == 0:
                polygons.append(shape(geom))

        return polygons

    def _analyze_polygon(self, polygon: Polygon) -> Optional[Dict]:
        """
        Aplica toda a lógica de filtragem, limpeza e cálculo de score.
        Retorna um dicionário com os dados se aprovado, ou None se rejeitado.
        """

        # 1. Filtro de Ruído:
        # Se a área for minúscula (ex: < 0.05m²), é sujeira de compressão ou pixel solto. Lixo.
        if polygon.area < self.config.min_noise_area:
            return None

        # 2. Simplificação:
        # Polígonos vindos de raster são "serrilhados" (escadinha de pixels).
        # O simplify suaviza as bordas, reduzindo drasticamente o número de vértices
        # e deixando o arquivo final leve para o QGIS, sem perder a forma geral.
        poly = polygon.simplify(self.config.simplify_tolerance, preserve_topology=True)

        # 3. Extração de Métricas (com Largura, Comprimento e Ratio)
        width, length, ratio = self._get_rotated_metrics(poly)
        
        # 4. Usa shapely para pegar a área real do polígonoq
        area = poly.area

        # Flag para saber se foi resgatado por regra especial
        is_risky = False
        
        # Se o maior que o limite definido, rejeita direto, ou seja, nem consideramos
        if ratio > self.config.ratio_max_absolute:
            return None

        # Zona de Risco: Se ratio estiver acima do limite seguro, devido ao postes estar muito inclinado na imagem rasgatamos
        if ratio > self.config.ratio_safe_limit:
            # Regra de Resgate: Só aceita se a área for compatível com um poste
            if self.config.rescue_min_area <= area <= self.config.rescue_max_area:
                is_risky = True  # Foi salvo pelo gongo
            else:
                return None  # Ratio ruim E área ruim = Lixo

        # 5. Cálculo de Score (Nota)
        final_score, score_shape, score_area = self._calculate_score(ratio, area)

        return {
            "geometry": poly,
            "tipo": "resgatado" if is_risky else "padrao",
            "ratio": round(ratio, 2),
            "area": round(area, 3),
            "score_shape": round(score_shape, 2),
            "score_area": round(score_area, 2),
            "score_final": round(final_score, 2),
        }

    def _get_rotated_metrics(self, poly: Polygon) -> Tuple[float, float, float]:
        """
        Calcula Largura, Comprimento e Ratio usando Retângulo Rotacionado.
        """

        # Cria a caixa envolvente mínima que pode girar.
        # Diferente de 'bounds' (que é sempre N/S/L/O), essa se ajusta à inclinação do objeto.
        # ou seja é o menor retângulo possível que envolve o polígono.
        rect = poly.minimum_rotated_rectangle
        # [x0, x1, x2, x3, x0]
        # [y0, y1, y2, y3, y0]
        x, y = rect.exterior.coords.xy

        # Pitágoras para achar tamanho das arestas
        edge_1 = math.sqrt((x[1] - x[0]) ** 2 + (y[1] - y[0]) ** 2)
        edge_2 = math.sqrt((x[2] - x[1]) ** 2 + (y[2] - y[1]) ** 2)

        if edge_1 == 0 or edge_2 == 0:
            return 0.1, 0.1, 1.0

        # Define largura como a menor aresta, comprimento como a maior para calculo do ratio
        width = min(edge_1, edge_2)
        length = max(edge_1, edge_2)

        # Evita divisão por zero
        if width == 0:
            return 0.1, length, 999.0

        # Retorna Largura, Comprimento e Ratio
        # Ratio sempre sera >= 1 (Length / Width)
        return width, length, (length / width)

    def _calculate_score(self, ratio: float, area: float) -> Tuple[float, float, float]:
        """
        Calcula a nota final (0.0 a 1.0) baseada em forma e área.
        """
        
        # Score Forma - RATIO
        # Se o ratio for bom (ratio de poste ideia é <= 3.0), nota máxima
        if ratio <= 3.0:
            s_shape = 1.0
        else:
            # Decaimento: Ratio 6.0 -> nota 0.5
            s_shape = 3.0 / ratio if ratio > 0 else 0

        # Score Área (Curva Gaussiana)
        sigma = 0.6
        diff = area - self.config.ideal_area
        s_area = math.exp(-(diff**2) / (2 * sigma**2))

        # Média Ponderada (50% Forma, 50% Área) - PODE SER AJUSTADO AQUI ATUALMENTE APENAS PEGANDO A MÉDIA SIMPLES
        final = (s_shape * 0.5) + (s_area * 0.5)

        return final, s_shape, s_area

    def _save_results(self, data: List[Dict], crs, output_path: str):
        """
        Salva a lista de dicionários como GeoPackage usando GeoPandas.
        """
        if not data:
            logger.warning("Nenhum candidato encontrado após análise morfológica.")
            return

        gdf = gpd.GeoDataFrame(data, crs=crs)
        gdf.to_file(output_path, driver="GPKG")
