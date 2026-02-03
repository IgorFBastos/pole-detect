import math
import os

import geopandas as gpd
import numpy as np

from tqdm import tqdm
from scipy.spatial import cKDTree
from src.config.settings import NEIGHBOR_ANALYSIS_CONFIG

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class NeighborAnalysisProcessor:

    def __init__(self):
        """
        Responsável por analisar a vizinhança dos postes detectados,
        identificando agrupamentos e padrões espaciais relevantes.
        """

        # Configurações de parametros da análise
        self.config = NEIGHBOR_ANALYSIS_CONFIG
        # Nome do arquivo de saída
        self.output_filename = self.config.filename_output

    def process(self, morphological_path, output_dir: str):
        """
        Método principal que orquestra a análise de vizinhança.
        """

        # Caminho completo do arquivo de saída
        output_path = os.path.join(output_dir, self.output_filename)

        gdf = gpd.read_file(morphological_path)

        if len(gdf) == 0:
            logger.warning("Nenhum candidato para analisar. Encerrando.")
            return

        # O KDTree precisa de uma lista de coordenadas [(x,y), (x,y)...]
        # Extraímos o centróide de cada polígono para representar sua posição e criamos essa matriz para o KDTree
        centroids = np.array(
            list(zip(gdf.geometry.centroid.x, gdf.geometry.centroid.y))
        )

        # Montamos uma arvore KD-Tree (binária) para buscas rápidas de vizinhança
        tree = cKDTree(centroids)

        # O método query_ball_point retorna uma lista de listas.
        # Ex: [[0, 5], [1], [2, 8, 9]] -> O ponto 0 tem o vizinho 5. O ponto 1 tá sozinho.
        neighbors = tree.query_ball_point(centroids, r=self.config.search_radius)

        scores_iso = []
        neighbor_counts = []

        for neighbor in tqdm(neighbors):

            # Remove ele mesmo da lista de vizinhos
            len_neighbor = len(neighbor) - 1

            # Cálculo Exponencial: e^(-k * N)
            # Se N=0 -> Nota 1.0 (Isolado, perfeito para poste)
            # Se N=5 -> Nota baixa (Provável arbusto/lixo)
            score = math.exp(-self.config.decay_factor * len_neighbor)

            scores_iso.append(round(score, 2))
            neighbor_counts.append(len_neighbor)

        # Adiciona as novas colunas ao GeoDataFrame
        gdf["vizinhos_count"] = neighbor_counts
        gdf["score_iso"] = scores_iso

        final_score = (gdf["score_shape"] + gdf["score_area"] + gdf["score_iso"]) / 3.0

        gdf["score_final"] = final_score.round(2)

        gdf.to_file(output_path, driver="GPKG")

        return output_path
