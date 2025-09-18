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
nombre_fichero_palabras = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/lista_BIGRAM_FIXED_001.txt'
nombre_fichero_TPM = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/TPM_BIGRAM_FIXED_001.txt'
# CARGAR DATOS
# # Cargamos las listas
listas_train = cg.cargar_lista_de_listas(nombre_archivo_train)
listas_test = cg.cargar_lista_de_listas(nombre_archivo_test)
listas_adaptadas,t,o = cg.adaptar_nuevas_listas(listas_train,listas_test)
lista_palabras = cg.lista_palabras_unicas(listas_train)
# Calculamos la matriz de BIGRAMS
matriz_pesos = cg.generar_matriz_bigrams(lista_palabras,listas_train)
# Asignamos la probabilidad de salto:
th = 0.4 
p_salto_v = th*np.ones(len(lista_palabras))
# Ponemos todo el peso de las aristas iguales o menos que el umbral a cero 
matriz_pesos[np.where(matriz_pesos<=th)]=0

# Usamos la aparicion como distribución de destino
destino_salto = cg.calcular_aparicion(listas_train,lista_palabras)
# Calculamos la matriz de salto
mat_trans_salto=cg.construir_matriz_transicion(p_salto_v,destino_salto,matriz_pesos)
# Guardar TPM y lista de palabras
cg.guardar_matriz(mat_trans_salto, nombre_fichero_TPM)
cg.guardar_lista_palabras(lista_palabras,nombre_fichero_palabras)









matriz_binaria,mat_p= cg.calcular_graph_cn(listas_train,lista_palabras,2,3,0.05,'medias')
# Inicializamos la matriz de transiciones de forma aleatoria
matriz_pesos = np.random.rand(len(lista_palabras),len(lista_palabras))
np.fill_diagonal(matriz_pesos, 0)
# Ponemos a cero las relaciones no significativas
matriz_pesos = matriz_pesos * matriz_binaria
destino_salto = np.random.rand(len(lista_palabras))
# Inicializamos la probabilidad de salto en 0 porque el metodo INVITE no contempla el salto
p_salto_v = np.random.rand(len(lista_palabras))
# Calculamos la matriz de salto
mat_trans_salto=cg.construir_matriz_transicion(p_salto_v,destino_salto,matriz_pesos)
# Cambiamos ceros para evitar logaritmo de 0
ceros = np.where(mat_trans_salto == 0)
mat_trans_salto[ceros] = 10**-8
# Generamos la matriz de parámetros beta
beta = torch.tensor(np.log(mat_trans_salto))
# Realizamos mascara:
mascara = np.ones(mat_trans_salto.shape)
# Ponemos a 0 (no optimizable) los elementos que no tienen relacion significativa
mascara[0,0]=0
for ix1,w1 in enumerate(lista_palabras):
        for ix2,w2 in enumerate(lista_palabras):
            mascara[ix1+1,ix2+1] = matriz_binaria[ix1,ix2]
            mascara[ix2+1,ix1+1] = matriz_binaria[ix2,ix1]


# Seleccionamos el coeficiente para evitar overfitting:
coef = 10**-5
# Configuramos el optimizador
optimizer = ASGDTransitionOptimizerFree(lista_palabras,mascara,B_ini=beta,learning_rate=100,coef = coef)
# Ajustamos el máximo de épocas
max_epochs = 100
min_increase = 0.00005
# Iniciamos bucle de optimización
# Inicializamos listas para recopilar los datos:
train_ll = list()
test_ll = list()
fig, ax = plt.subplots()
for epoch in range(max_epochs):
    optimizer.step(listas_train)
    if (epoch + 1) % 5 == 0:
        ax.cla()
        print(f"Epoch {epoch+1}:")
        # Obtenemos la matriz de transición actual:
        mat_trans = optimizer.get_transition_matrix()
        mat_trans[0,0]=0
        # Calculamos la verosimilitud de los datos para seguimiento
        a,b = cg.evaluar_LL(lista_palabras,listas_train,mat_trans)
        tr_ll = np.exp(-a/sum(len(l) for l in listas_train))
        a_T,b_T = cg.evaluar_LL(lista_palabras,listas_adaptadas,mat_trans)
        t_ll = np.exp(-a_T/sum(len(l) for l in listas_adaptadas))
        print("La verosimilitud actual de entrenamiento es: "+ str(tr_ll)+ ' y la de test es : '+str(t_ll)+'.')
        train_ll.append(tr_ll)
        test_ll.append(t_ll)
        ax.plot(train_ll)
        ax.plot(test_ll)
        # Comprobamos que el proceso de mejora continúa.
        delta = 1
        if len(train_ll)>=2:
            delta = abs(train_ll[-2]-train_ll[-1])
        if delta<min_increase:
            break
        plt.pause(0.1)
# Hacemos un proceso de aprendizaje más fino        
optimizer.learning_rate=10
# Ajustamos el máximo de épocas
max_epochs = 100
min_increase = 0.00005
# Iniciamos bucle de optimización
# Inicializamos listas para recopilar los datos:
train_ll = list()
test_ll = list()
fig, ax = plt.subplots()
for epoch in range(max_epochs):
    optimizer.step(listas_train)
    if (epoch + 1) % 5 == 0:
        ax.cla()
        print(f"Epoch {epoch+1}:")
        # Obtenemos la matriz de transición actual:
        mat_trans = optimizer.get_transition_matrix()
        mat_trans[0,0]=0
        # Calculamos la verosimilitud de los datos para seguimiento
        a,b = cg.evaluar_LL(lista_palabras,listas_train,mat_trans)
        tr_ll = np.exp(-a/sum(len(l) for l in listas_train))
        a_T,b_T = cg.evaluar_LL(lista_palabras,listas_adaptadas,mat_trans)
        t_ll = np.exp(-a_T/sum(len(l) for l in listas_adaptadas))
        print("La verosimilitud actual de entrenamiento es: "+ str(tr_ll)+ ' y la de test es : '+str(t_ll)+'.')
        train_ll.append(tr_ll)
        test_ll.append(t_ll)
        ax.plot(train_ll)
        ax.plot(test_ll)
        # Comprobamos que el proceso de mejora continúa.
        delta = 1
        if len(train_ll)>=2:
            delta = abs(train_ll[-2]-train_ll[-1])
        if delta<min_increase:
            break
        plt.pause(0.1)


mat_trans_salto = optimizer.get_transition_matrix()
mat_trans_salto[0,0]=0
mat_trans_salto[np.where(mat_trans_salto<10**-5)]=0
mat_trans_salto = cg.normalizar_matriz(mat_trans_salto)
# Guardar TPM y lista de palabras
cg.guardar_matriz(mat_trans_salto, nombre_fichero_TPM)
cg.guardar_lista_palabras(lista_palabras,nombre_fichero_palabras)
