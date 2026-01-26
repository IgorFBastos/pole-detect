import os
import cv2
import rasterio
import numpy as np
import geopandas as gpd

from tqdm import tqdm
from shapely.ops import unary_union
from rasterio.enums import Resampling
from rasterio import features, windows
from rasterio.transform import from_bounds


from src.config.settings import GradientConfig
from src.utils.logger import setup_logger
from src.utils.file_io import File_io

logger = setup_logger(__name__)

class GradientBuilder:
    
    def __init__(self, config: GradientConfig):
        self.config = config
    
    def build_gradient(self, tif_path: str, poly_path: str, line_path: str, output_path: str) -> str:
        
        filename = File_io.get_filename_without_extension(tif_path)
        output_tif = os.path.join(output_path, f"{filename}_gradient.tif")
        
        # Tamanho do Tile para Processamento em Blocos
        # Definimos um tamanho fixo de tile para processar a imagem em pedaços
        # Isso evita sobrecarregar a memória RAM
        TILE_SIZE = 1024 
        
        # Definimos um tamanho de pixel "virtual" para trabalhar
        # Definimos uma resolução fixa de trabalho para todo o processamento
        # Isso reduz drasticamente o uso de memória e acelera o processamento
        # O nosso .tif de teste tem 0.03m por pixel, mas vamos trabalhar com 0.5m que para esse caso pode ser o suficiente
        WORK_RESOLUTION_METERS = 0.5
        
        # Espessura da linha central (Referência)
        # Definimos uma espessura fixa para a linha central na resolução de trabalho
        # Usamos 0.5 metros para garantir que a linha seja visível na resolução reduzida 
        AXIS_THICKNESS_METERS = 0.5
        
        try:
            with rasterio.open(tif_path) as src:
                # Leitura dos Metadados Georáficos
                crs = src.crs
                transform = src.transform
                profile = src.profile.copy()
                
                # Resolução Original do TIF
                original_res = transform[0] # Ex: 0.03m
                
                # Fator de Redução (Scale Factor)
                # Se orig=0.03 e work=0.5 -> Scale = 0.06 (Reduzimos 16x o tamanho da imagem)
                # O cálculo fica ~256x mais rápido (16*16).
                # Nesse caso conseguimos processar imagens enormes sem travar a RAM e mais rapidamente.
                scale_factor = original_res / WORK_RESOLUTION_METERS
                              
                
                # Precisamos tentar evitar o problema de borda ao processar em tiles.
                # Para isso, adicionamos um "padding" (margem extra) em cada tile.
                # Esse padding é calculado para cobrir a maior distância possível
                # que o gradiente pode se propagar, garantindo que qualquer tile consiga ver a linha central.
                
                # Para isso vamos calcular a distancia do ponto mais distante da borda do polígono até a linha central usando nossa função calculate_max_distance_border_to_line.
                
                # Carregamso os vetores para calcular a geometria combinada
                gdf_poly, gdf_line = self._load_vectors(poly_path, line_path, crs)
                
                # Calculamos a distância máxima em metros
                max_distance_border_to_line = self._calculate_max_distance_border_to_line(gdf_poly, gdf_line)
                
                # Adicionamos uma margem de segurança de 10%
                SAFE_MAX_WIDTH = max_distance_border_to_line * 1.1
                
                # Agora podemos definir o padding da borda para garantir que cada tile veja a linha central
                PADDING_PX = int(SAFE_MAX_WIDTH / original_res)
                
                HARDWARE_LIMIT = 8192  # Limite de pixels para evitar estouro de memória
                if PADDING_PX > HARDWARE_LIMIT:
                    print(f"AVISO: Padding calculado ({PADDING_PX}) excedeu o limite seguro. Travando em {HARDWARE_LIMIT}.")
                    PADDING_PX = HARDWARE_LIMIT
                                
                
                logger.info(f"Resolução Original: {original_res:.4f} m")
                logger.info(f"Resolução de Cálculo: {WORK_RESOLUTION_METERS} m (Fator: {scale_factor:.4f})")
                logger.info(f"Padding Visual: {PADDING_PX} px")
                
                # --- CARREGAMENTO DE VETORES ---
                logger.info("Carregando vetores...")
                
                # Como vamos reduzir a resolução, precisamos ajustar a espessura da linha central também para evitar que ela suma no momento que reduzimos a imagem.
                # obs: reduzimos a imagem para ganhar velocidade e memória, mas a linha precisa continuar visível nessa resolução reduzida.
                gdf_line['geometry'] = gdf_line.geometry.buffer(AXIS_THICKNESS_METERS / 2)
                
                # Fizemos aqui apenas fizemos a indentação correta do código existente abaixo para evitar que os indices sejam contruidos no loop de tiles.
                # Fizemos aqui apenas por motivos de clareza do código.
                _ = gdf_poly.cx[0:0, 0:0]
                _ = gdf_line.cx[0:0, 0:0]
                
                # Atualizamos o profile para o novo arquivo de saída
                # Aqui definimos parâmetros importantes para o GeoTIFF de saída
                profile.update(
                    dtype=rasterio.uint8,   # Definimos o tipo de dado como uint8 (0-255)
                    count=1,                # Apenas 1 banda (Mapa de Probabilidade)
                    nodata=0,               # Valor de NoData como 0 (Fundo Preto)
                    compress=None,          # Sem compressão para evitar perda de qualidade
                    bigtiff='YES',          # Suporte a BigTIFF para arquivos grandes
                    tiled=True,             # Habilita o armazenamento em tiles
                    blockxsize=TILE_SIZE,   # Define o tamanho do tile
                    blockysize=TILE_SIZE    # Define o tamanho do tile
                )
                
                
                # --- PROCESSAMENTO EM TILES ---
                
                # Aqui criamos um plano de janelas (tiles) para processar a imagem em pedaços
                # Isso evita sobrecarregar a memória RAM ao lidar com imagens grandes
                # Criamos a lista (grade) de janelas (tiles) a serem processadas como um mapa para o rasterio
                windows_list = []
                for row in range(0, src.height, TILE_SIZE):
                    height = min(TILE_SIZE, src.height - row)
                    for col in range(0, src.width, TILE_SIZE):
                        width = min(TILE_SIZE, src.width - col)
                        windows_list.append(windows.Window(col, row, width, height))
                                         
                        
                # Abrimos o arquivo de saída para escrita
                with rasterio.open(output_tif, 'w', **profile) as dst:
                    
                    # Processamos cada tile individualmente
                    for window in tqdm(windows_list, desc="", unit="tile"):
                        
                        # 1. Definir a Janela Expandida com o padding que calculamos antes
                        # Devido aos calculos que fizemos conseguimos ter a certeza que a linha central estará visível em qualquer tile desse tamanho.
                        # obs: temos a certeza apenas se o PADDING_PX for menor que HARDWARE_LIMIT definido acima
                        
                        # padded_window: Window(col_off=-3584, row_off=-3584, width=8192, height=8192)
                        # padded_window: Window(col_off=-2560, row_off=-3584, width=8192, height=8192)
                        # padded_window: Window(col_off=-1536, row_off=-3584, width=8192, height=8192)

                        # Matriz em pixeis da janela expandida
                        padded_window = windows.Window(
                            window.col_off - PADDING_PX,       # Novo X (Começo mais à esquerda)
                            window.row_off - PADDING_PX,       # Novo Y (Começo mais acima)
                            window.width + (PADDING_PX * 2),   # Nova Largura (Original + Esquerda + Direita)
                            window.height + (PADDING_PX * 2)   # Nova Altura (Original + Cima + Baixo)
                        )
                        
                        
                        # 2. Com a Janela Expandida, Pegamos os Metadados Geográficos dessa janela
                        # Esses metadados são essenciais para garantir que o rasterizado caia no lugar certo
                        # Entrada: (col_off=-3584, row_off=-3584, width=8192, height=8192)
                        # Saída: (xmin=450000.5, ymin=7200000.1, xmax=450060.5, ymax=7200060.1)
                        padded_bounds = windows.bounds(padded_window, transform)
                        
                        # Pegamos os metadados
                        xmin, ymin, xmax, ymax = padded_bounds
                        
                        # Verificamos aqui se nos pontos xmin:xmax e ymin:ymax temos geometrias
                        # Basicamente é como se carrimbassemos um retângulo nessa área espacial e víssemos se tem polígono 
                        # Irá guardar as geometrias locais do poligono para esse tile especifico
                        local_poly = gdf_poly.cx[xmin:xmax, ymin:ymax]
                        if local_poly.empty:
                            continue # Tile vazio, tudo preto
                        
                        # Como a linha esta dentro do polígono, se o polígono não tem nada, a linha também não terá,  logo não precisa da verificaçãoa acima 
                        # Irá guardar as geometrias locais da linha para esse tile especifico
                        local_line = gdf_line.cx[xmin:xmax, ymin:ymax]

                        # --- AQUI FIZEMOS A REDUÇÃO PARA AUMENTAR A VELOCIDADE ---
                        
                        # 3. Criar ambiente de Baixa Resolução (Low Res)
                        # Calculamos o tamanho reduzido dessa janela expandida
                        small_height = int(padded_window.height * scale_factor)
                        small_width = int(padded_window.width * scale_factor)
                        
                        # Se ficou muito pequeno (ex: borda mínima), garante 1px
                        if small_width == 0 or small_height == 0: continue
                        
                        # Criamos aqui a shape (Altura, Largura) da versão reduzida
                        small_shape_tile = (small_height, small_width)
                        
                        # Criamos uma Transformada (Georeferenciamento) para a versão pequena
                        # Isso garante que rasterizar nela caia no lugar certo
                        small_transform_tile = from_bounds(xmin, ymin, xmax, ymax, small_width, small_height)
                        
                        # 4. Rasterizar e Calcular em Baixa Resolução 
                        # Criamos uma tela (uma imagem) para o poligono com essa resolução reduzida
                        # A tela agora possui piceis com valores 0 e 1 dependendo de onde esta o polygono

                        mask_poly_small = self._rasterize(local_poly, small_shape_tile, small_transform_tile)
                        if not np.any(mask_poly_small): continue

                        # Fizemos o mesmo para a linha
                        mask_line_small = self._rasterize(local_line, small_shape_tile, small_transform_tile)
                        
                        # Cálculo Matemático da probabilidade
                        prob_small = self._calculate_distance(mask_poly_small, mask_line_small)
                        
                        # 5. Upscale (Esticar de volta)
                        # Esticamos o resultado pequeno para o tamanho original da janela expandida
                        target_shape_padded = (int(padded_window.height), int(padded_window.width))
                        
                        # Usamos INTER_LINEAR para suavizar os pixels gigantes ao esticar
                        prob_padded = cv2.resize(prob_small, (target_shape_padded[1], target_shape_padded[0]), interpolation=cv2.INTER_LINEAR)
                        
                        # 6. Recorte do Miolo (Tira o Padding)
                        start_row = PADDING_PX
                        end_row = PADDING_PX + int(window.height)
                        start_col = PADDING_PX
                        end_col = PADDING_PX + int(window.width)
                        
                        prob_tile = prob_padded[start_row:end_row, start_col:end_col]
                        
                        
                        # Verificação de segurança para bordas da imagem
                        if prob_tile.shape != (window.height, window.width):
                            h, w = prob_tile.shape
                            dst.write(prob_tile, 1, window=windows.Window(window.col_off, window.row_off, w, h))
                        else:
                            dst.write(prob_tile, 1, window=window)
                        

                    dst.build_overviews([2, 4, 8, 16, 32, 64], Resampling.average)
                    dst.update_tags(ns='rio_overview', resampling='average')
                         
            return output_tif
            
        except Exception as e:
            logger.error(f"Erro Fatal: {e}")
            raise e
        
    
    
    def _calculate_distance(self, mask_poly, mask_line):
        """
        Cálculo feito na matriz reduzida (Low Res).
        """
        # Inverte Linha
        line_inv = cv2.bitwise_not(mask_line * 255)
        dist_to_line = cv2.distanceTransform(line_inv, cv2.DIST_L2, 5)
        
        # Distância Borda
        dist_to_border = cv2.distanceTransform(mask_poly, cv2.DIST_L2, 5)
        
        # Razão
        total_width = dist_to_line + dist_to_border
        total_width[total_width == 0] = 0.001
        
        ratio = dist_to_border / total_width
        
        # Gaussiana
        sigma = 0.5 
        x = 1.0 - ratio 
        gaussian = np.exp(- (x**2) / (2 * (sigma**2)))
        
        # Config
        delta = self.config.center_value - self.config.border_value
        prob = self.config.border_value + (gaussian * delta)
        
        # Não aplicamos máscara de polígono aqui, deixamos para aplicar a Máscara HD no final
        # para garantir bordas perfeitas. Mas multiplicamos por mask_poly para limpar o fundo grosso.
        prob = prob * mask_poly
        
        return (prob * 255).astype(np.uint8)

    
    def _load_vectors(self, poly_path, line_path, target_crs):
        try:
            gdf_poly = gpd.read_file(poly_path)
            gdf_line = gpd.read_file(line_path)
            if gdf_poly.empty or gdf_line.empty: raise ValueError("Vetores vazios")
            if gdf_poly.crs is None: gdf_poly.set_crs(epsg=4326, inplace=True)
            if gdf_line.crs is None: gdf_line.set_crs(epsg=4326, inplace=True)
            if gdf_poly.crs != target_crs: gdf_poly = gdf_poly.to_crs(target_crs)
            if gdf_line.crs != target_crs: gdf_line = gdf_line.to_crs(target_crs)
            return gdf_poly, gdf_line
        except Exception as e: raise ValueError(f"Erro vetor: {e}")
        
        
    def _calculate_max_distance_border_to_line(self, gdf_poly, gdf_line):
        
        if gdf_poly.empty or gdf_line.empty: 
            return 0.0
        
        # Garantimos que as geometrias estejam unidas em uma única forma para cada tipo (necessario para uar o hausdorff_distance)
        poly_geom = unary_union(gdf_poly.geometry)
        line_geom = unary_union(gdf_line.geometry)   
        
        if poly_geom is None or line_geom is None:
            return 0.0
        
        # Simplificamos levemente a geometria (1m) para o cálculo da distância ser instantâneo
        # Isso não afeta a qualidade final, só acelera essa medição inicial.
        poly_simple = poly_geom.simplify(1.0)
        line_simple = line_geom.simplify(1.0)
        
        # Hausdorff Distance: É a maior distância entre dois conjuntos.
        # Basicamente: "Quão longe está o ponto mais distante do polígono em relação à linha?"
        max_dist_meters = poly_simple.hausdorff_distance(line_simple)
        
        return max_dist_meters
        

    def _rasterize(self, gdf, shape, transform):
        if gdf.empty: return np.zeros(shape, dtype=np.uint8)
        geometries = [(geom, 1) for geom in gdf.geometry]
        mask = features.rasterize(shapes=geometries, out_shape=shape, transform=transform, fill=0, all_touched=True, dtype=np.uint8)
        return mask