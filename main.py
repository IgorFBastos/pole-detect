import sys
import os
import argparse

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

from src.processors.mask_polinomial_extractor import MaskPolinomialExtractor
from src.processors.morphological_analysis import MorphologicalAnalysis
from src.processors.neighbor_analysis import NeighborAnalysisProcessor

# Configura o Logger para este arquivo
logger = setup_logger(__name__)


def parse_arguments():
    """
    Configura e processa os argumentos passados via terminal.
    Retorna um objeto com as variáveis: args.orto, args.polinomial, args.output
    """
    parser = argparse.ArgumentParser(
        description="Pole Detect Pipeline: Processamento de Imagens de Drone"
    )

    # Argumentos Obrigatórios Posicionais
    parser.add_argument(
        "orto", type=str, help="Caminho completo para o arquivo .tif orto de entrada"
    )

    parser.add_argument(
        "polinomial",
        type=str,
        help="Caminho completo para o arquivo .tif polinomial de entrada",
    )

    # Argumento Opcional: A pasta de saída (se não passar, usa data/processed)
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/processed",
        help="Diretório onde os resultados serão salvos",
    )

    return parser.parse_args()


def main():

    args = parse_arguments()

    # 2. Validação Inicial
    if not os.path.exists(args.orto):
        logger.error(f"O arquivo orto não foi encontrado: {args.orto}")
        sys.exit(1)

    if not os.path.exists(args.polinomial):
        logger.error(f"O arquivo polinomial não foi encontrado: {args.polinomial}")
        sys.exit(1)

    # 3. Preparação do Ambiente
    filename = File_io.get_filename_without_extension(args.orto)

    # Cria a pasta de saída se não existir
    File_io.ensure_directory_exists(args.output)

    logger.info("=" * 50)
    logger.info(f"Iniciando Detecção de postes")
    logger.info(f"Arquivo: {filename}")
    logger.info(f"Saída:   {args.output}")
    logger.info("=" * 50)

    try:
        # ------------ Geração do gradiente funcional ------------

        # # step 1: mask_generator...
        # logger.info("[1/4] Gerando Polígono...")
        # polygon = PolygonGenerator(GEO_CONFIG)
        # polygon_path = polygon.generate_polygon(args.orto, args.output)

        # # step 2: centerline...
        # logger.info("[2/4] Gerando Linha Central...")
        # centerline = CenterlineExtractor(LINE_CONFIG)
        # centerline_path = centerline.generate_centerline(polygon_path, args.output)

        # # step 3: gradient...
        # logger.info("[3/4] Gerando Gradiente...")
        # gradient = GradientBuilder(GRAD_CONFIG)
        # gradient_path = gradient.build_gradient(
        #     args.orto, polygon_path, centerline_path, args.output
        # )

        # # step 4: extração de candidatos
        # logger.info("[4/4] Aplicando mascara no polinomial...")
        # extractor = MaskPolinomialExtractor()
        # mask_path = extractor.generate_mask(args.polinomial, args.output)
        
        # mask_path = '/home/igor/global/G3/scripts/pole-detect-v2/data/processed/odm_orthophoto_mask.tif'
        
        # step 5: filtragem e exportação (Validação e Vetorização)
        # logger.info("[5/5] reduzindo a mascara a poligonos e aplicando uma analise morfologica...")
        # morphological_analysis = MorphologicalAnalysis()
        # morphological_path = morphological_analysis.process(
        #     mask_path=mask_path, 
        #     output_dir=args.output,
        # )
        
        morphological_path = '/home/igor/global/G3/scripts/pole-detect-v2/data/processed/morphological_analysis.gpkg'
        
        #  step 6: analise de vizinhança
        logger.info("[6/6] analisando a vizinhança dos objetos detectados...")
        neighbor_analysis = NeighborAnalysisProcessor()
        neighbor_analysis.process(
            morphological_path=morphological_path,
            output_dir=args.output,
        )

        logger.info("=" * 55)
        logger.info("Processamento finalizado com sucesso!")
       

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
