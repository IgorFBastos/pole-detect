import os
import numpy as np
from affine import Affine

# Imports do projeto
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class SpatialValidator:
    """
    Carrega o Mapa de Gradiente de Probabilidade (.npz) na memória RAM e atua como
    um motor de consulta rápida.
    
    Função Principal: Converter Coordenadas do Mundo (UTM) -> Coordenadas da Imagem (Pixel)
    e retornar a probabilidade de estar proximo da linha central.
    """

    def __init__(self, npz_path: str):
        self.npz_path = npz_path
        self.prob_matrix = None
        self.inverse_transform = None
        self.is_loaded = False
        
        self._load_data()
        
    def _load_data(self):
        """"
        Carrega o arquivo numpy compactado e prepara a Transformada Affine.
        """
        
        if not os.path.exists(self.npz_path):
            logger.error(f"Gradient file not found: {self.npz_path}")
            return

        try:
            # Carrega o arquivo .npz (que é um zip de arrays numpy)
            package = np.load(self.npz_path, allow_pickle=True)
            
            # 1. Extrai a Matriz de Probabilidade
            self.prob_matrix = package['data'] # Nome da chave que usamos no File_io
            
            # 2. Reconstrói a Transformada (Affine)
            # O Rasterio salva a transform como 6 ou 9 números. O Affine precisa de 6.
            transform_data = package['transform']
            if transform_data.shape == (3, 3):
                # Pega os primeiros 6 elementos da matriz 3x3
                t_params = transform_data[:2].flatten()
                self.transform = Affine(*t_params)
            else:
                self.transform = Affine(*transform_data[:6])
            
            # 3. Calcula a Inversa (World -> Pixel)
            # Esta é a operação pesada. Fazemos uma vez aqui para ser rápido depois.
            self.inverse_transform = ~self.transform
            
            self.is_loaded = True
            
            
        except Exception as e:
            logger.error(f"Failed to load spatial data: {e}")
            self.is_loaded = False
    
    
    def validate_point(self, x_utm: float, y_utm: float, min_confidence: float = 0.5) -> dict:
        """
        Verifica se uma coordenada UTM é válida baseada no mapa de gradiente.

        Args:
            x_utm, y_utm: Coordenadas reais (Easting/Northing).
            min_confidence: O valor mínimo (0.0 a 1.0) para considerarmos "Aprovado".

        Returns:
            dict: { 'valid': bool, 'probability': float, 'status': str }
        """
        # Verificação de segurança básica
        if not self.is_loaded:
            return {'valid': False, 'probability': 0.0, 'status': 'ERRO_NAO_CARREGADO'}

        try:
            # 1. Converter UTM -> Pixel (Matemática Matricial)
            # Usamos a inversa pré-calculada. O resultado são coordenadas float (ex: 50.4, 100.9)
            col_float, row_float = self.inverse_transform * (x_utm, y_utm)
            
            # Convertemos para inteiros pois índices de matriz são sempre inteiros
            col = int(col_float)
            row = int(row_float)

            h, w = self.prob_matrix.shape

            # 2. Checar Limites da Imagem (Bounds Check)
            # Verifica se o ponto caiu fora do tamanho da imagem.
            # (Ex: Coordenada negativa ou maior que a largura da imagem)
            if not (0 <= col < w and 0 <= row < h):
                return {
                    'valid': False, 
                    'probability': 0.0, 
                    'status': 'FORA_DA_IMAGEM'
                }

            # 3. Ler a Probabilidade na Matriz
            # Acessamos o pixel específico [linha, coluna]
            prob = float(self.prob_matrix[row, col])

            # 4. Regras de Decisão (O Juiz)
            
            # Caso A: Probabilidade quase zero (Fundo preto / Mato longe)
            if prob <= 0.001:
                return {'valid': False, 'probability': 0.0, 'status': 'FORA_DA_REGIAO'}
            
            # Caso B: Probabilidade alta (Acima do que definimos como confiável)
            if prob >= min_confidence:
                return {'valid': True, 'probability': prob, 'status': 'VALIDO'}
            
            # Caso C: Probabilidade baixa (Borda da estrada ou área duvidosa)
            else:
                return {'valid': False, 'probability': prob, 'status': 'BAIXA_CONFIANCA'}

        except Exception as e:
            logger.error(f"Erro de validação em {x_utm}, {y_utm}: {e}")
            return {'valid': False, 'probability': 0.0, 'status': 'ERRO_RUNTIME'}

    
        