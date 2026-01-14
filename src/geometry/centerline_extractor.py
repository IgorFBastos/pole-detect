import os
import warnings
import networkx as nx
import geopandas as gpd
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge
from centerline.geometry import Centerline

# Imports do projeto
from src.config.settings import CenterlineConfig
from src.utils.logger import setup_logger
from src.utils.file_io import File_io

logger = setup_logger(__name__)

# Ignora avisos chatos da biblioteca centerline sobre geometria
warnings.filterwarnings("ignore")


class CenterlineExtractor:
    """
    Responsável por calcular o esqueleto matemático (Voronoi) dentro do polígono
    e limpar os ramos para deixar apenas a linha central principal.
    """
    
    def __init__(self, config: CenterlineConfig):
        self.config = config
    
    
    def generate_centerline(self, polygon_path: str, output_dir: str) -> str:
        """
        Pipeline: Ler Polígono -> Calcular Centroide (Voronoi) -> Limpar Ramos -> Salvar.
        """
        filename = File_io.get_filename_without_extension(polygon_path)
        output_path = os.path.join(output_dir, f"{filename}_centerline.geojson")
        
        try:
            # 1. Carregar Polígono como GeoDataFrame
            polygon_to_gdf = self._load_polygon_as_gdf(polygon_path)
            
            # 2. Pegamos a geometria do polígono (assumindo que só tem 1 no arquivo)
            polygon = polygon_to_gdf.geometry.iloc[0]
            
            # 3. Calcular Linha Central (Voronoi)
            centerline_skeleton = self._create_voronoi_skeleton(polygon)
            
            # 4. Extrai a Linha Principal (Remove Ramos com djikstra)
            centerline = self._extract_main_centerline(centerline_skeleton)
            
            if centerline.is_empty:
                raise ValueError(f"Não foi possível extrair uma linha central válida para {filename}")
            
            # 5. Suaviza a linha central 
            smoothed_line = centerline.simplify(self.config.smoothing_factor, preserve_topology=True)
            
            # Reverte para coordenadas geográficas (Lat/Lon) para salvar
            self._save_to_geojson(smoothed_line, output_path)
        
    
        except Exception as e:
            logger.error(f"Erro ao gerar linha central para {filename}: {e}")
            raise e
        
        return output_path
    
    
    def _load_polygon_as_gdf(self, polygon_path: str) -> gpd.GeoDataFrame:
        """Lê o GeoJSON e converte para EPSG:3857 (Web Mercator / Metros)."""
        gdf = gpd.read_file(polygon_path)
        
        if gdf.empty:
            raise ValueError(f"O GeoDataFrame carregado está vazio: {polygon_path}")

        gdf = gdf.to_crs(epsg=3857)
        
        return gdf
    
    def _create_voronoi_skeleton(self, polygon):
        """Usa a biblioteca 'centerline' para criar o esqueleto geométrico."""
        # interpolation_distance define a densidade de pontos (resolução)
        return Centerline(polygon, interpolation_distance=self.config.resolution_voronoi).geometry

    
    def _extract_main_centerline(self, multi_line) -> LineString:
        """
        Extrai a linha central principal do esqueleto usando grafos e Dijkstra.:
        1. Converte linhas em Grafo.
        2. Acha as pontas mais distantes.
        3. Retorna o caminho entre elas.
        """
        # Se o resultado já for uma linha simples, retorna ela
        if isinstance(multi_line, LineString):
            return multi_line

        # 1. Construir Grafo
        graph = nx.Graph()
        for line in multi_line.geoms:
            # Pega coord inicial e final de cada segmento
            u = line.coords[0]
            v = line.coords[-1]
            # Adiciona aresta com 'peso' igual ao comprimento (para o Dijkstra saber a distância)
            graph.add_edge(u, v, weight=line.length, geometry=line)

        # 2. Remover ilhas desconexas (pequenos rabiscos soltos)
        if not nx.is_connected(graph):
            largest_component = max(nx.connected_components(graph), key=len)
            graph = graph.subgraph(largest_component).copy()

        # 3. Achar o Diâmetro (O caminho mais longo)
        # Usamos uma heurística de 2 passos (Double Dijkstra) para ser rápido
        nodes = list(graph.nodes())
        if not nodes:
            return LineString()

        # Passo A: Achar o ponto mais longe de um ponto aleatório (nó 0)
        start_node = nodes[0]
        length_from_start = nx.single_source_dijkstra_path_length(graph, start_node, weight='weight')
        farthest_node_A = max(length_from_start, key=length_from_start.get)

        # Passo B: Achar o ponto mais longe do ponto A (isso nos dá o ponto B)
        length_from_A = nx.single_source_dijkstra_path_length(graph, farthest_node_A, weight='weight')
        farthest_node_B = max(length_from_A, key=length_from_A.get)

        # Pegar o caminho entre A e B
        path_nodes = nx.shortest_path(graph, farthest_node_A, farthest_node_B, weight='weight')
        
        # 4. Reconstruir a geometria a partir dos nós
        segments = []
        for i in range(len(path_nodes) - 1):
            u = path_nodes[i]
            v = path_nodes[i+1]
            segments.append(graph[u][v]['geometry'])
            
        # Funde os segmentos numa linha única
        return linemerge(segments)
    
    
    def _save_to_geojson(self, line_geometry, output_path):
        """Salva reprojetando de volta para WGS84 (GPS Global)."""
        # Criamos um GeoDataFrame temporário em metros (3857)
        gdf = gpd.GeoDataFrame(geometry=[line_geometry], crs="EPSG:3857")
        
        # Convertemos para Lat/Lon (4326)
        gdf = gdf.to_crs(epsg=4326)
        
        gdf.to_file(output_path, driver="GeoJSON")