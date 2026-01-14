from dataclasses import dataclass

@dataclass
class GeometryConfig:
    max_dimension: int = 2048
    smoothing_factor: float = 3.0
    
@dataclass
class CenterlineConfig:
    resolution_voronoi: float = 0.5
    smoothing_factor: float = 1.0
    
@dataclass
class GradientConfig:
    max_dimension: int = 2048
    center_value: float = 0.9
    border_value: float = 0.1
    influence_range: float = 100.0
    

    
GEO_CONFIG = GeometryConfig()
LINE_CONFIG = CenterlineConfig()
GRAD_CONFIG = GradientConfig()