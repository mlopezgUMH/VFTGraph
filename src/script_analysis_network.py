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
nombre_archivo_TPM = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/TPM_INVITE_001.txt'
nombre_archivo_lista ='G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/lista_INVITE_001.txt'
# Nombre del fichero de salida (EXCEL):
archivo_salida = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/resultados_graphgen_001.xlsx'
# Filas del fichero excel
fila_gll = 29
fila_resto = 13
# CARGAR DATOS
# # Cargamos las listas
listas_train = cg.cargar_lista_de_listas(nombre_archivo_train)
listas_test = cg.cargar_lista_de_listas(nombre_archivo_test)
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
# Generamos las listas sinteticas con el modelo
listas_sinteticas = cg.crear_lista_sintetica(mat_trans_salto,dist,matriz_pesos,listas_train,lista_palabras)
# Modificamos las listas de validación para adaptar las palabras idiosincráticas
listas_adaptadas,_,_ = cg.adaptar_nuevas_listas(listas_train,listas_test)
####################################################################
# EVALUAMOS LA VEROSIMILITUD GLOBAL (gLL)
# Evaluamos los datos de entrenamiento
data_train = cg.evaluacion_final(mat_trans_salto,lista_palabras,listas_train)
# Evaluamos los datos de test
data_test = cg.evaluacion_final(mat_trans_salto,lista_palabras,listas_adaptadas)
# Evaluamos los datos sinteticos
data_sint = cg.evaluacion_final(mat_trans_salto,lista_palabras,listas_sinteticas)
# Calculamos el p-value de que las listas de test coincidan con las de training
p_val_test = cg.test_KS_discreto_beta(data_test['Raw'],data_train['Datos'][1], data_train['Datos'][2], n=1000, vis=False)
# Calculamos el p-value de que las listas sinteticas coincidan con las de training
p_val_sint = cg.test_KS_discreto_beta(data_sint['Raw'],data_train['Datos'][1], data_train['Datos'][2], n=1000, vis=False)
# Mostramos las distribuciones de training, test y sinteticas
plt.figure()
plt.title(model)
plt.plot(data_train['Grafica'][0],data_train['Grafica'][1],label = 'Entranamiento')
plt.plot(data_test['Grafica'][0],data_test['Grafica'][1],label = 'Test')
plt.plot(data_sint['Grafica'][0],data_sint['Grafica'][1],label = 'Sintética')
plt.legend()
# Calculamos el overlap entre distribuciones:
overlap_test,overlap_sint = cg.calcular_overlap_gll(data_train,data_test,data_sint)
# Guardamos los datos del analisis de verosimilitud global
cg.guardar_datos_gll(model,data_train,data_test,data_sint,p_val_test,
                      overlap_test,p_val_sint,overlap_sint,archivo_salida,fila_gll)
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
########################################################################
# EVALUAMOS LA VEROSIMILITUD POR FRECUENCIA (fLL)
# Parametros de la distribución ajustada a los datros de entrenamiento
probs_nll_train = cg.evaluar_aparicion(listas_train,listas_train,lista_palabras)
# Ajustamos la distribución de verosimilitudes a una beta
alpha,beta_param, loc, scale = beta.fit(probs_nll_train, floc=0, fscale=1)  # Forzamos [0,1]
# Calculamos la verosimilitud de cada lista
probs_nll_sint = cg.evaluar_aparicion(listas_sinteticas,listas_train,lista_palabras)
# Ajustamos la distribución de verosimilitudes a una beta
alpha_sint,beta_param_sint, loc, scale = beta.fit(probs_nll_sint, floc=0, fscale=1)  # Forzamos [0,1]
# Comprobamos si los datos podrían provenir de la beta de entrenamiento
p_value_sint = cg.test_KS_discreto_beta(probs_nll_sint, alpha, beta_param, n=1000, vis=False)
# Comprobamos si los datos provienen de su propia beta
p_value_sint_own = cg.test_KS_discreto_beta(probs_nll_sint, alpha_sint, beta_param_sint, n=1000, vis=False)

# Graficar la curva de la distribución ajustada
plt.figure()
x= np.linspace(0,1,100)
probs = beta.pdf(x, alpha, beta_param)
plt.plot(x,probs, 'blue', linewidth=2, label="Training data")
probs = beta.pdf(x, alpha_sint, beta_param_sint)
plt.plot(x,probs, 'green', linewidth=2, label="Synthetic data")
plt.title("Word frequency lieklihood - "+model+" -")
plt.legend()
plt.show()
# Calcular el overlap:
overlap = cg.calcular_overlap_fll(alpha, beta_param,alpha_sint, beta_param_sint)
# Guardamos los datos de fLL en EXCEL
cg.guardar_datos_fll(alpha_sint, beta_param_sint,model,p_salto,p_value_sint,
                      p_value_sint_own,overlap,fila_resto,archivo_salida)
########################################################################
# EVALUAMOS LOS BIGRAMS NORMALIZADOS
# Analizamos los datos de entrenamiento para normalizar:
# En primer lugar necesitamos definir los bigrams relevantes:
CN_mat,CN_pvalues = cg.calcular_graph_cn(listas_train,lista_palabras,2,2,0.05,'medias')
# Calculamos los bigrams que hay en las listas:
num_bigrams = cg.calcular_bigrams_relevantes(listas_train,lista_palabras,CN_mat)    
# Vamos a normalizar por la longitud de la lista:
# Calculamos las longitudes de las listas
l_train = np.array([len(l) for l in listas_train])
l_test = np.array([len(l) for l in listas_test])
# Identificamos la relación entre delta(L) y número de bigrams
x = np.asarray(l_train)
y = num_bigrams
slope, intercept, r_value, p_value, std_err = linregress(x, y)
y_hat = y - (x-np.mean(x)) * slope 
mu = np.mean(y_hat)
sigma = np.std(y_hat)
avg_lon = np.mean(l_train)
# Calculamos el numero de bigrams normalizados
y_hat = cg.normalized_bigrams(listas_sinteticas,lista_palabras,CN_mat,slope,avg_lon)

# Comprobamos si los resultados de la sintetica provienen de la distribucion de training
result = kstest(y_hat, lambda x: norm.cdf(x, loc=mu, scale=sigma))
p_value_sint = result.pvalue
# Comprobamos si los resultados de la sintetica siguen una normal
mu_sint = np.mean(y_hat)
sigma_sint = np.std(y_hat)
result = kstest(y_hat, lambda x: norm.cdf(x, loc=mu_sint, scale=sigma_sint))
p_value_sint_own = result.pvalue
# Graficamos los resultados
x = np.linspace(-4.5, 11, 100)
pdf = norm.pdf(x, mu, sigma)
plt.figure()
plt.plot(x,pdf,'b',label = "Training data")
pdf = norm.pdf(x, mu_sint, sigma_sint)
plt.plot(x,pdf,'g',label = "Synthetic data")
plt.title("Normalized number of bigrams - INVITE CN -")
plt.legend()
plt.show()
# Definir las PDFs
p = lambda x: norm.pdf(x, mu, sigma)
q = lambda x: norm.pdf(x, mu_sint, sigma_sint)
# Función mínima entre las dos
min_pdf = lambda x: np.minimum(p(x), q(x))
# Calcular el overlap
from scipy.integrate import quad
overlap, _ = quad(min_pdf, -4, 10)

# Calculo de R2, calculamos el número de cada tipo de bigram relevante:
r2,a,b,c = cg.calcular_R2_nnb(CN_mat,lista_palabras,listas_train,listas_sinteticas)
cg.plot_with_interpolated_x(a,b, c, n=10,m=10)

cg.guardar_datos_nB(model,p_salto,p_value_sint,p_value_sint_own,
                     mu_sint,sigma_sint,overlap,r2,fila_resto,archivo_salida)