
import rasterio 

import geopandas as gpd


path_input = "/home/igor/global/G3/scripts/pole-detect-v2/data/processed/neighbor_analysis.gpkg"
path_raster = "/home/igor/global/G3/scripts/pole-detect-v2/data/processed/odm_orthophoto_gradient.tif"
path_output = "/home/igor/global/G3/scripts/pole-detect-v2/data/processed/score_final.gpkg"

# 1. Carregar o arquivo original
gdf = gpd.read_file(path_input)

# Listas para armazenar os novos dados
pixel_values = []
avg_scores = []
prod_scores = []

# 2. Abrir o raster e processar
with rasterio.open(path_raster) as src:
    # Garantir que o CRS do GPKG seja o mesmo do Raster
    if gdf.crs != src.crs:
        gdf = gdf.to_crs(src.crs)
    
    for index, row in gdf.iterrows():
        # Lógica do centroide e pixel (conforme sua imagem)
        centroid = row.geometry.centroid
        coord = [(centroid.x, centroid.y)]
        
        # Captura o valor do pixel e normaliza por 255.0
        pv = list(src.sample(coord))[0][0] / 255.0
        pixel_values.append(pv)
        
        # Pega os scores existentes
        s1, s2, s3 = row["score_shape"], row["score_area"], row["score_iso"]
        
        # Calcula as notas finais (Média e Produto)
        avg = (s1 + s2 + s3 + pv) / 4.0
        prod = s1 * s2 * s3 * pv
        
        avg_scores.append(avg)
        prod_scores.append(prod)

# 3. Adicionar as novas colunas ao GeoDataFrame
gdf['pixel_value'] = pixel_values
gdf['valor_fina_avg'] = avg_scores
gdf['valor_final_prod'] = prod_scores

# 4. Salvar em um novo arquivo GPKG
gdf.to_file(path_output, driver="GPKG")

print(f"Novo arquivo salvo com sucesso em: {path_output}")
    



    