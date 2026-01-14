import sys
import os
import argparse
import logging

# Importa nossas ferramentas recém-criadas
from src.utils.logger import setup_logger
from src.utils.file_io import File_io

from src.config.settings import GEO_CONFIG
from src.config.settings import LINE_CONFIG
from src.config.settings import GRAD_CONFIG

from src.geometry.polygon_generator import PolygonGenerator
from src.geometry.centerline_extractor import CenterlineExtractor
from src.geometry.gradient_builder import GradientBuilder

from src.analysis.spatial_validator import SpatialValidator

# Configura o Logger para este arquivo
logger = setup_logger(__name__)

def parse_arguments():
    """
    Configura e processa os argumentos passados via terminal.
    Retorna um objeto com as variáveis: args.input, args.output, etc.
    """
    parser = argparse.ArgumentParser(
        description="Pole Detect Pipeline: Processamento de Imagens de Drone"
    )

    # Argumento Obrigatório: O arquivo TIF de entrada
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Caminho completo para o arquivo .tif de entrada (Raw)'
    )

    # Argumento Opcional: A pasta de saída (se não passar, usa data/processed)
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='data/processed',
        help='Diretório onde os resultados serão salvos'
    )

    return parser.parse_args()

def main():
    
    args = parse_arguments()

    # 2. Validação Inicial
    if not os.path.exists(args.input):
        logger.error(f"O arquivo de entrada não foi encontrado: {args.input}")
        sys.exit(1) 

    # 3. Preparação do Ambiente
    filename = File_io.get_filename_without_extension(args.input)
    
    # Cria a pasta de saída se não existir
    File_io.ensure_directory_exists(args.output)

    logger.info("=" * 50)
    logger.info(f"Iniciando Detecção de postes")
    logger.info(f"Arquivo: {filename}")
    logger.info(f"Saída:   {args.output}")
    logger.info("=" * 50)

    try:

        # step 1: mask_generator...
        logger.info("[1/3] Gerando Polígono... (Pendente)")
        polygon = PolygonGenerator(GEO_CONFIG)
        polygon_path = polygon.generate_polygon(args.input, args.output)
        logger.info("[1/3] Poligono Gerado... (Sucesso)")
        
        
        # step 2: centerline...
        logger.info("[2/3] Extraindo Linha Central... (Pendente)")
        centerline= CenterlineExtractor(LINE_CONFIG)
        centerline_path = centerline.generate_centerline(polygon_path, args.output)
        logger.info("[2/3] Linha Central Extraída... (Sucesso)")
        
        # step 3: gradient...
        logger.info("[3/3] Calculando Gradiente... (Pendente)")
        gradient = GradientBuilder(GRAD_CONFIG)
        gradient_path = gradient.build_gradient(args.input, polygon_path, centerline_path, args.output)
        logger.info(f"[3/3] Gradiente Calculado... (Sucesso)")
        
        logger.info("=" * 55)
        logger.info("Processamento finalizado com sucesso!")
        
        
        # ----------------------------------------------------------------------------------------
        logger.info("Iniciando Testes de Validação de pontos......")
        
        # 1. Carregar o validador com o arquivo .npz que acabamos de criar
        validator = SpatialValidator(gradient_path)
        # 2. Pontos de Teste (Simulação)
        # Vamos usar coordenadas que você usou nos testes anteriores
        # O YOLO, no futuro, vai enviar milhares desses pontos automaticamente.
     
        pontos_teste = [
            {"nome": "Ponto Poste proximo ", "x": 488377.519, "y": 7391109.839}, 
            {"nome": "Ponto teste borda",      "x": 488322.53,       "y": 7391004.77},    
            {"nome": "Ponto fora do orto",   "x": 488437.36,       "y": 7390987.30}     
        ]
        
        logger.info(f"{'PONTO':<25} | {'PROB':<8} | {'STATUS'}")
        logger.info("-" * 55)

        for pt in pontos_teste:
            # Pergunta ao validador: "Aceita esse ponto com 30% de confiança?"
            resultado = validator.validate_point(pt['x'], pt['y'], min_confidence=0.5)
            
            # Formatação bonita para o log
            icone = "✅" if resultado['valid'] else "❌"
            prob_texto = f"{resultado['probability']*100:.1f}%"
            
            logger.info(f"{pt['nome']:<25} | {prob_texto:<8} | {icone} {resultado['status']}")

        
        
    except KeyboardInterrupt:
        logger.warning("\nProcessamento interrompido pelo usuário.")
        sys.exit(0)
        
    except Exception as e:
        logger.error(f"Erro Crítico: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()