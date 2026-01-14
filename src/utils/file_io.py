import os
import numpy as np
from src.utils.logger import setup_logger


logger = setup_logger(__name__)


class File_io:
    """
    Classe utilitária para operações de leitura e escrita de arquivos.
    """

    @staticmethod
    def ensure_directory_exists(path: str) -> None:
        """Cria o diretório se ele não existir (funciona recursivamente)."""
        if not os.path.exists(path):
            try:
                os.makedirs(path, exist_ok=True)
            except OSError as e:
                logger.error(f"Falha ao criar diretório {path}: {e}")
    
    @staticmethod
    def save_numpy_data(filepath: str, **kwargs) -> bool:
        """
        Salva dados em arquivo .npz comprimido.
        Uso: save_numpy_data('arquivo', dados=matriz, transform=t)
        """
        try:
            # garante a extensão correta
            if not filepath.endswith('.npz'):
                filepath += '.npz'
            
            np.savez_compressed(filepath, **kwargs)
            return True
        except Exception as e:
            logger.error(f"Erro ao salvar arquivo {filepath}: {e}")
            return False
    
    @staticmethod
    def get_filename_without_extension(path: str) -> str:
        """Retorna 'imagem' a partir de '/caminho/para/imagem.tif'"""
        return os.path.splitext(os.path.basename(path))[0]