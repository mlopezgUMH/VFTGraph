import compute_grafo as cg
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import beta
matplotlib.use('TkAgg')  # Usa el backend TkAgg
plt.ion()
##################################################################
# SCRIPT FOR CREATING A TPM USING FE
##################################################################
# NOMBRES DE FICHEROS DE ENTRADA Y SALIDA
# Nombre de los ficheros de listas
nombre_archivo_train = 'ropa_train_supl.csv'
nombre_archivo_test = 'ropa_test_supl.csv'
# Nombre de los ficheros de salida:
nombre_fichero_palabras = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/lista_NRW_001.txt'
nombre_fichero_TPM = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/TPM_NRW_001.txt'
# CARGAR DATOS
# # Cargamos las listas
listas_train = cg.cargar_lista_de_listas(nombre_archivo_train)
# Hacemos 5 sets para determinar hiperparámetros:
train_sets,test_sets = cg.partir_en_5_aleatorio(listas_train)
# Ajustamos el parámetro de probabilidad de salto uniforme
p_salto = 0.8
# Calculamos el modelo:
lista_palabras = cg.lista_palabras_unicas(listas_train)
matriz_binaria = cg.generar_graph_NRW(listas_train,lista_palabras)
aparicion = cg.calcular_aparicion(listas_train,lista_palabras)
p_salto_v = p_salto * np.ones(len(aparicion))
mat_trans_salto=cg.construir_matriz_transicion(p_salto_v,aparicion,matriz_binaria)
# Guardar TPM y lista de palabras
cg.guardar_matriz(mat_trans_salto, nombre_fichero_TPM)
cg.guardar_lista_palabras(lista_palabras,nombre_fichero_palabras)

