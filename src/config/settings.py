from dataclasses import dataclass


@dataclass
class GeometryConfig:
    max_dimension: int = 2048
    smoothing_factor: float = 2.0


@dataclass
class CenterlineConfig:
    resolution_voronoi: float = 0.5
    smoothing_factor: float = 1.0


@dataclass
class GradientConfig:
    max_dimension: int = 2048
    center_value: float = 0.9
    border_value: float = 0.1
    influence_range: float = 80.0


@dataclass
class MaskPolinomialExtractorConfig:
    threshold: int = 50.0
    min_area_m2: float = 0.3
    max_area_m2: float = 7.0
    
    
@dataclass
class MorphologicalAnalysisConfig:
    # Arquivo de Saída
    filename_output = "morphological_analysis.gpkg"
    
    # Parâmetros de Limpeza e Performance
    simplify_tolerance = 0.05  # Metros (5cm)
    min_noise_area = 0.05      # Metros² (Menor que isso é lixo)
    
    # Parâmetros de Geometria (O "Ratio")
    ratio_ideal = 1.0          # Quadrado perfeito
    ratio_safe_limit = 5.0     # Até aqui é considerado normal (inclinado)
    ratio_max_absolute = 12.0  # Acima disso é FIO com certeza (corte final)
    
    # Parâmetros de Resgate (Para o poste de ratio 9.5)
    # Se o ratio for alto, só aceita se a área estiver entre esses valores:
    rescue_min_area = 0.3      
    rescue_max_area = 3.0
    
    # Parâmetros de Score
    ideal_area = 1.0          # Referência para nota máxima

class NeighborConfig:
    
    filename_output = "neighbor_analysis.gpkg"
    # Raio de busca (em metros). 
    # Se tiver alguém a menos de 5m, é suspeito. 
    # Um poste nunca fica a 5m do outro (geralmente é 30m+).
    search_radius = 10.0 
    
    # Fator de Decaimento (Sigma)
    # Controla o quão rápido a nota cai se tiver vizinhos.
    decay_factor = 0.5 
    
    # Pesos Finais do Score Global
    # Agora temos 3 juízes: Forma, Área e Isolamento
    weight_shape = 0.40  # 40%
    weight_area = 0.30   # 30%
    weight_iso = 0.30    # 30% (Isolamento)

GEO_CONFIG = GeometryConfig()
LINE_CONFIG = CenterlineConfig()
GRAD_CONFIG = GradientConfig()
MASK_POLINOMIAL_EXTRACTOR_CONFIG = MaskPolinomialExtractorConfig()
MORPHOLOGICAL_ANALYSIS_CONFIG = MorphologicalAnalysisConfig()
NEIGHBOR_ANALYSIS_CONFIG = NeighborConfig()
