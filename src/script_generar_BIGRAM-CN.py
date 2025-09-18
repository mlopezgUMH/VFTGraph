import torch
import numpy as np
import compute_grafo as cg
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
matplotlib.use('TkAgg')  # Usa el backend TkAgg
plt.ion()

###################################################################
# Este script sirve para entrenar una TPM a partir de listas siguiendo 
# el método BIGRAM-FIXED
###################################################################
# Iniciamos el script:
# NOMBRES DE FICHEROS DE ENTRADA Y SALIDA
# Nombre de los ficheros de listas
nombre_archivo_train = 'ropa_train_supl.csv'
nombre_archivo_test = 'ropa_test_supl.csv'
# Nombre de los ficheros de salida:
nombre_fichero_palabras = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/lista_BIGRAM_CN_001.txt'
nombre_fichero_TPM = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/TPM_BIGRAM_CN_001.txt'
# CARGAR DATOS
# # Cargamos las listas
listas_train = cg.cargar_lista_de_listas(nombre_archivo_train)
listas_test = cg.cargar_lista_de_listas(nombre_archivo_test)
listas_adaptadas,t,o = cg.adaptar_nuevas_listas(listas_train,listas_test)
lista_palabras = cg.lista_palabras_unicas(listas_train)
# Calculamos la matriz de BIGRAMS
matriz_pesos = cg.generar_matriz_bigrams(lista_palabras,listas_train)
# IDentificamos los vinculos significativos:
matriz_binaria,mat_p= cg.calcular_graph_cn(listas_train,lista_palabras,2,3,0.05,'medias')
# Ponemos todo el peso de las aristas iguales o menos que el umbral en el salto. 
# Lo expresamos como porcentaje del total de pesos y ponemos los pesos a cero 
p_salto_v = np.zeros(len(lista_palabras))
for row2 in range(len(lista_palabras)):
    s = np.sum(matriz_pesos[row2,:])
    elim = np.where(matriz_binaria[row2,:]==0)
    n = np.sum(matriz_pesos[row2,elim])
    p_salto_v[row2]=n/s
    matriz_pesos[row2,elim]=0
# Usamos la aparicion como distribución de destino
destino_salto = cg.calcular_aparicion(listas_train,lista_palabras)
# Calculamos la matriz de salto
mat_trans_salto=cg.construir_matriz_transicion(p_salto_v,destino_salto,matriz_pesos)
# Guardar TPM y lista de palabras
cg.guardar_matriz(mat_trans_salto, nombre_fichero_TPM)
cg.guardar_lista_palabras(lista_palabras,nombre_fichero_palabras)




