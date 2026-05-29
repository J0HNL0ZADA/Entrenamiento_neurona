import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt  #libreria para crear graficos

def obtenerDatos_pokemon(tipo):

    """
    descarga datos de las relaciones de daño desde la pokeAPI
    
    parametros: nombre del tipo de pokemon (agua, fuego, planta)
 
    retorna: dataframe de pandas con las realciones de daño
    """

    url = f"https://pokeapi.co/api/v2/type/{tipo}"
    
    params ={
        "tipo": type
    }
    #realiza peticion GET a la API
    respuesta = requests.get(url, params=params)

    # verifica si la peticion fue exitosa
    if respuesta.status_code != 200:
        raise Exception(f"error en la API: {respuesta.status_code}")
    
    #convierte en formato json
    datos_json = respuesta.json()
    rel = datos_json["damage_relations"]

    # extraer relaciones y contruir filas
    filas =[]

    # doble damage es con que tipos le gana
    # half damage es con que tipos pierde
    # no damage es con que tipos no le hace nada

    for t in rel["double_damage_to"]: #fire vs ice --> gana
        filas.append({"tipo_atacante": tipo, "tipo_defensor": t["name"], "resultado": "gana"})

    for t in rel["half_damage_to"]: #fire vs water --> pierde
        filas.append({"tipo_atacante": tipo, "tipo_defensor": t["name"], "resultado": "pierde"})

    for t in rel["no_damage_to"]:  #fire vs dragon --> nulo
        filas.append({"tipo_atacante": tipo, "tipo_defensor": t["name"], "resultado": "nulo"})

    df = pd.DataFrame(filas) #usa pandas para crear y retornar el dataframe

    return df

# ejecutar descarga----------------
#fuego-agua-planta-electrico-psiquico-roca-tierra-volador-dragon
tipos=["fire", "water", "grass", "electric", "psychic",
        "rock", "ground", "flying", "ice", "dragon",
        "bug", "poison", "ghost", "steel", "dark",
        "fighting", "normal", "fairy"]

#llama y descarga las relaciones de cata tipo y las une
df_total = pd.DataFrame()
for tipo in tipos:
    df_tipo = obtenerDatos_pokemon(tipo)
    df_total = pd.concat([df_total, df_tipo], ignore_index=True)
    print(f"Descargado: {tipo}")

print(f"\nRegistros descargados: {len(df_total)}")
print(df_total.head())
print(df_total.dtypes)

# ------------------------------------------------------------
# ------- Exploracion-----------

# informacion general 1
# print ("\n=== forma del dataset ===")
# print(df_total.head)

# print("\n=== primeros registros ===")
# print(df_total.head(10))

# # valores nulos 2 
# print("\n=== valores nulos por columna ===")
# print(df_total.isnull().sum())

# informacion mas especifica
print("\n=== enfrentamientos donde gana ===")
print(df_total[df_total["resultado"] == "gana"].to_string(index=False))

print("\n=== enfrentamientos donde pierde ===")
print(df_total[df_total["resultado"] == "pierde"].to_string(index=False))

print("\n=== enfrentamientos donde es nulo ===")
print(df_total[df_total["resultado"] == "nulo"].to_string(index=False))


# eliminar filas con nulos si las hay 3 
df_total = df_total.dropna() 

# visualizar distribucion de resultados 4
conteo = df_total["resultado"].value_counts()

plt.figure(figsize =(8, 4))#tamaño de la tabla (8 filas, 4 columnas)
plt.bar(conteo.index, conteo.values, color = ["#00e5ff", "#ff4444", "#aaaaaa"])  #grafico barras
plt.title("distribucion de resultado de combate")                                       #titulo grafico
plt.xlabel("resultado")
plt.ylabel("cantidad de enfrentamientos")
plt.tight_layout()
plt.savefig("distribucion_resultados.png", dpi = 120)
plt.show()                                                                              #muestra grafico

print(f"\ntotal de enfrentamientos:{len(df_total)}")  
print(f"\ndistribucion:\n{conteo}")
#no hay outliners porque solo existen 3 resultados gana, pierde, nulo
#================================================================================

#guardo toda la informacion para usarla en el entrenamiento de la IA
df_total.to_csv("dataset_pokemon.csv", index = False) 
print("Dataset guardado como dataset_pokemon.csv")