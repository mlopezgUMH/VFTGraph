import compute_grafo as cg
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import linregress, beta,norm,kstest
from sklearn.metrics import r2_score
matplotlib.use('TkAgg')  # Usa el backend TkAgg
plt.ion()

##################################################################
# SCRIPT FOR ANALYZING A MODELLING TECHNIQUE
model = 'INVITE'
##################################################################
# NOMBRES DE FICHEROS DE ENTRADA Y SALIDA
# Nombre de los ficheros de listas
nombre_archivo_train = 'ropa_train_supl.csv'
nombre_archivo_test = 'ropa_test_supl.csv'
# Nombre del fichero de matriz de probabilidades de transición y lista
# de palabras únicas:
nombre_archivo_TPM = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/TPM_INVITE_CN_001.txt'
nombre_archivo_lista ='G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/lista_INVITE_CN_001.txt'
# Nombre del fichero de salida (EXCEL):
archivo_salida = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/resultados_graphgen_001.xlsx'
# CARGAR DATOS
# # Cargamos las listas
listas_train = cg.cargar_lista_de_listas(nombre_archivo_train)
# Obtenemos la lista de palabras y la matriz de transición
mat_trans_salto,lista_palabras = cg.cargar_TPM(nombre_archivo_TPM,nombre_archivo_lista)
##################################################################
# DESCOMPONER LA MATRIZ DE TRANSICION
# Ponemos los valores pequeños de mat_trans_salto a cero
mat_trans_salto[np.where(mat_trans_salto<10**-6)]=0
# Obtenemos la distribucion de salto
dist = mat_trans_salto[0,1:]
# Obtenemos los pesos
matriz_pesos = mat_trans_salto[1:,1:]
# Obtenemos el vector de salto
p_salto_v = mat_trans_salto[1:,0]
if len(set(p_salto_v))<=2:
    p_salto = min(p_salto_v)
else:
    p_salto='NA'
####################################################################
# Calculamos la matriz de transición
mat_trans_salto=cg.construir_matriz_transicion(p_salto_v,dist,matriz_pesos)
######################################################################
# VISUALIZAR LA RED
aparicion = cg.calcular_aparicion(listas_train,lista_palabras)
diametro_nodos = cg.tamano_nodos(aparicion,200,5000)
G = cg.generar_grafo(lista_palabras,matriz_pesos>0)
print('El grafo tiene '+ str(G.number_of_nodes())+ ' nodos.')
G = cg.limpiar_grafo(G)
print('El grafo limpio tiene '+ str(G.number_of_nodes())+ ' nodos.')
G = cg.label_edges(G,lista_palabras,mat_trans_salto)
G = cg.label_nodes(G,lista_palabras,mat_trans_salto)
G, comms, colors = cg.calcular_comunidades(G)
pos = cg.dibujar_grafo(G,150,300, 2000,
                       node_sizes=[diametro_nodos[lista_palabras.index(w)] for w in G.nodes],
                       node_colors=colors)

aisladas = np.where(mat_trans_salto[1:,0]==1)
palabras_aisladas = [lista_palabras[i] for i in aisladas[0]]
d_salto_v = mat_trans_salto[0,1:]
d_salto_aisladas = d_salto_v[aisladas]

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Ejemplo de datos
palabras = palabras_aisladas
valores = d_salto_aisladas  # en tanto por unidad (0–1)

# Crear DataFrame y ordenar
df = pd.DataFrame({"Palabra": palabras, "Valor": valores})
df = df.sort_values("Valor", ascending=False).reset_index(drop=True)
df["Valor_pct"] = df["Valor"] * 100

# Parámetro: máximo de palabras por gráfico
max_palabras = 50
bloques = [df[i:i+max_palabras] for i in range(0, len(df), max_palabras)]

# Número de bloques
n = len(bloques)

# Escala global del eje X
xmax = df["Valor_pct"].max() * 1.1  # un 10% extra de margen

# Crear subplots en paralelo
fig, axes = plt.subplots(
    nrows=1, ncols=n, figsize=(6*n, 20), sharey=False, constrained_layout=True
)
if n == 1:
    axes = [axes]

# Colormap: verde (alto) → rojo oscuro (bajo)
cmap = plt.cm.get_cmap("RdYlGn_r")

for ax, bloque in zip(axes, bloques):
    colors = cmap(1-bloque["Valor"].values/df["Valor"].max())  # valores normalizados 0-1

    ax.barh(bloque["Palabra"], bloque["Valor_pct"], color=colors)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Value (%)")
    ax.set_title(f"Tokens {bloque.index.min()+1}–{bloque.index.max()+1}")

    # Quitar los bordes (spines)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Etiquetas al final de cada barra
    for i, (v, palabra) in enumerate(zip(bloque["Valor_pct"], bloque["Palabra"])):
        ax.text(v, i, f"{v:.4f}%", va="center", ha="left", fontsize=7, color="black")
        #ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=7)
fig.suptitle("Probability of landing on isolated tokens", fontsize=16, weight="bold")

#plt.tight_layout()
plt.show()
