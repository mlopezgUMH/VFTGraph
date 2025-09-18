import compute_grafo as cg
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import beta
matplotlib.use('TkAgg')  # Usa el backend TkAgg
plt.ion()
##################################################################
# SCRIPT FOR ANALYZING TRAINING AND TESTING DATA
##################################################################
# NOMBRES DE FICHEROS DE ENTRADA Y SALIDA
# Nombre de los ficheros de listas
nombre_archivo_train = 'ropa_train_supl.csv'
nombre_archivo_test = 'ropa_test_supl.csv'
# Nombre del fichero de salida (EXCEL):
archivo_salida = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/resultados_graphgen_001.xlsx'
# CARGAR DATOS
# # Cargamos las listas
listas_train = cg.cargar_lista_de_listas(nombre_archivo_train)
listas_test = cg.cargar_lista_de_listas(nombre_archivo_test)

#####################################################
# ANALIZAMOS LA LONGITUD DE LAS LISTAS
################################################
# Calculamos las longitudes de las listas
l_train = np.array([len(l) for l in listas_train])
l_test = np.array([len(l) for l in listas_test])
# Comprobamos que siguen la misma distribución
mu, sigma, n_words, probs = cg.ajustar_normal_discretizada(l_train)
p_value_train,D_train,D_real_train = cg.test_KS_discreto(l_train,n_words,probs,n=1000)
p_value_test,D_test,D_real_test = cg.test_KS_discreto(l_test,n_words,probs,n=1000)
mu_test, sigma_test, n_words_t, probs_t = cg.ajustar_normal_discretizada(l_test)
p_value_test_own,D_test_own,D_real_test_own = cg.test_KS_discreto(l_test,n_words_t,probs_t,n=1000)
if p_value_test>0.05:
    print('No se puede descartar que las longitudes de los datos de test \nsigan la misma distribución que las longitudes de los datos de \ntrain (p='+str(p_value_test)+')')
else:
    print('Puede descartarse que las longitudes de los datos de test \nsigan la misma distribución que las longitudes de los datos de \ntrain (p='+str(p_value_test)+')')
plt.figure()
# Graficar la curva de la distribución ajustada
plt.plot(n_words,probs, 'k-', linewidth=2, label="Fitted distribution")
# Crear histogramas normalizados (frecuencia relativa)
a,b = np.histogram(l_train,bins=n_words-0.5,density=True)
plt.bar(0.3+b[0:-1],a,width = 0.4, label="Training")
a,b = np.histogram(l_test,bins=n_words-0.5,density=True)
plt.bar(0.7+b[0:-1],a,width = 0.4, label="Test")
# Añadir etiquetas y título
plt.xlabel("List length")
plt.ylabel("Relative frequency / Probability density")
plt.title("Distribution of number of words per list")
# Añadir leyenda
plt.legend()
# Mostrar la gráfica
plt.show()
# Hacemos una tabla para guardar los datos en excel:

header = ['Data', 'Avg. number of words', 'Std. dev.','p_value','p_value(own)']
row_1 = ['Train',mu,sigma,p_value_train,p_value_train]
row_2 = ['Test',mu_test, sigma_test,p_value_test,p_value_test_own]
df_listlength = pd.DataFrame([row_1,row_2],columns=header)


#######################################################
# ANALIZAMOS LA FRECUENCIA DE LAS PALABRAS DE LAS LISTAS
################################################
# Obtenemos la lista de palabras
lista_palabras = cg.lista_palabras_unicas(listas_train)
# Calculamos la media geométrica de la frecuencia de las palabras de cada lista
probs_nll_train = cg.calcular_media_geom_aparicion(listas_train,listas_train,lista_palabras)
# Ajuste de la distribución Beta
alpha, beta_param, loc, scale = beta.fit(probs_nll_train, floc=0, fscale=1)  # Forzamos [0,1]
# Calculamos la media geométrica de la frecuencia de las palabras de cada lista de test
# Si las palabras no están en la lista de palabras de entrenamiento se sustituyen por 
# palabras idiosincráticas de la lista de entrenamiento.
listas_adaptadas,_,_ = cg.adaptar_nuevas_listas(listas_train,listas_test)
probs_nll_test = cg.calcular_media_geom_aparicion(listas_train,listas_adaptadas,lista_palabras)
# Ajuste de la distribución Beta
alpha_test, beta_param_test, loc, scale = beta.fit(probs_nll_test, floc=0, fscale=1)  # Forzamos [0,1]

p_value_train = cg.test_KS_discreto_beta(probs_nll_train,alpha, beta_param, n=1000, vis=False)
p_value_test = cg.test_KS_discreto_beta(probs_nll_test, alpha, beta_param, n=1000, vis=False)
p_value_test_own = cg.test_KS_discreto_beta(probs_nll_test, alpha_test, beta_param_test, n=1000, vis=False)

# Crear la figura y el primer eje
fig, ax1 = plt.subplots()
ax1.set_xlim(0, 0.6)
# Graficar la curva de la distribución ajustada
x= np.linspace(0,1,100)
probs = beta.pdf(x, alpha, beta_param)
ax1.plot(x,probs, 'k-', linewidth=2, label="Fitted distribution - TRAINING -")
if p_value_test<0.05:
    probs_test = beta.pdf(x, alpha_test, beta_param_test)
    ax1.plot(x,probs_test, 'g-', linewidth=2, label="Fitted distribution - TESTING -")

# Crear histogramas normalizados (frecuencia relativa)
bins = np.linspace(0,1.0,51)
a,b = np.histogram(probs_nll_train,bins=bins,density=True)
ax1.bar(0.00625+b[0:-1],a,width = 0.0075, label="Training")
a,b = np.histogram(probs_nll_test,bins=bins,density=True)
ax1.bar(0.01375+b[0:-1],a,width = 0.0075, label="Test")
# Añadir etiquetas y título
ax1.set_xlabel("Frequency likelihood")
ax1.set_ylabel("Relative frequency / Probability density")
ax1.set_yticks(range(0,9,1))
ax1.set_ylim(0, 9)
plt.title("Distribution of Frequency likelihood in Training and Testing Data")
# Añadir leyenda
ax1.legend(loc='upper right')
plt.show()

# Cálcular solape
overlap = cg.calcular_overlap_fll(alpha, beta_param,alpha_test, beta_param_test)
if p_value_test<0.05:
    print('Puede descartarse que la verosimilitud de frecuencia de los datos \nde training y de testing procedan de la misma ditribución \n (p='+str(p_value_test)+')')
    if overlap >0.85:
        print(f'Sin embargo, el solape entre distribuciones es del {overlap:.1%}.')
    else:
        print(f'Además, el solape entre distribuciones es del {overlap:.1%}.')
else:
    print('NO puede descartarse que la verosimilitud de frecuencia de los datos \nde training y de testing procedan de la misma ditribución \n (p='+str(p_value_test)+')')
    print(f'Y, además, el solape entre distribuciones es del {overlap:.1%}.')

# Hacemos una tabla para guardar los datos en excel:

header = ['Data', 'Pr. jump', 'p_value(train)','p_value(own)','alpha','beta','low 75','mode','high 75','Overlap']
aux = cg.shortest_credible_interval(alpha, beta_param, alpha=0.75)
row_1 = ['Train','DNA',1,p_value_train,alpha,beta_param,aux[0],cg.beta_mode(alpha, beta_param),aux[1],1]
aux = cg.shortest_credible_interval(alpha_test, beta_param_test, alpha=0.75)
row_2 = ['Test','DNA',p_value_test,p_value_test_own,alpha_test,beta_param_test,aux[0],cg.beta_mode(alpha_test, beta_param_test),aux[1],overlap]
df_fll = pd.DataFrame([row_1,row_2],columns=header)

#######################################################
# ANALIZAMOS LA EL NUMERO DE BIGRAMS NORMALIZADO
################################################
# En primer lugar necesitamos definir los bigrams relevantes:
# Goñi:
CN_mat,CN_pvalues = cg.calcular_graph_cn(listas_train,lista_palabras,2,2,0.05,'medias')
# Calculamos los bigrams que hay en las listas:
num_bigrams = cg.calcular_bigrams_relevantes(listas_train,lista_palabras,CN_mat)    
# Vamos a normalizar por la longitud de la lista:
# Identificamos la relación entre delta(L) y número de bigrams
x = np.asarray(l_train)
y = num_bigrams
# Los datos se correlacionan con la longitud:
plt.figure()
plt.title('Absolut number of relevant bigrams vs. length of list')
plt.scatter(x,y,label = 'Absolut number of relevant bigrams')
from scipy.stats import linregress
from scipy.stats import linregress, pearsonr
slope, intercept, r_value, p_value, std_err = linregress(x, y)
y_hat = y - (x-np.mean(x)) * slope 
corr_initial, _ = pearsonr(x, y)
corr_final, _ = pearsonr(x, y_hat)
plt.figure()
plt.title('Normalized number of relevant bigrams vs. length of list')
plt.scatter(x,y_hat,label = 'Normalized number of relevant bigrams')
plt.show()
# Calculamos la distribución de los datos normalizados:
data = y_hat
mu = np.mean(data)
sigma = np.std(data)
x = np.linspace(0, max(data), 100)
from scipy.stats import norm
pdf = norm.pdf(x, mu, sigma)
from scipy.stats import kstest
result = kstest(data, lambda x: norm.cdf(x, loc=mu, scale=sigma))
plt.figure()
plt.plot(x,pdf,label=f"Training - Fitted p={result.pvalue:.4f}")
plt.title("Normalized number of relevant bigrams")
a,b = np.histogram(data, bins=np.arange(-0.5, np.round(max(data))+1, 1), density=True)
plt.bar(0.3+b[0:-1],a,width = 0.4, label="Training")

p_value_train = result.pvalue.copy()
mu_train = mu
sigma_train = sigma
# Calculamos la distribución de los datos de test:
num_bigrams = cg.calcular_bigrams_relevantes(listas_adaptadas,lista_palabras,CN_mat)  
x = np.asarray(l_test)
y_hat = num_bigrams - (x-np.mean(x)) * slope
mu_test = np.mean(y_hat)
sigma_test = np.std(y_hat)
result = kstest(y_hat, lambda x: norm.cdf(x, loc=mu, scale=sigma))
p_value_test = result.pvalue.copy()
result = kstest(y_hat, lambda x: norm.cdf(x, loc=mu_test, scale=sigma_test))
p_value_test_own = result.pvalue.copy()
a,b = np.histogram(y_hat, bins=np.arange(-0.5, np.round(max(data))+1, 1), density=True)
plt.bar(0.7+b[0:-1],a,width = 0.4, label="Testing")
plt.legend(loc='upper right')
# Cálcular solape
overlap = cg.calcular_overlap_nnb(mu_train, sigma_train,mu_test, sigma_test)
if p_value_test<0.05:
    print('Puede descartarse que la verosimilitud de frecuencia de los datos \nde training y de testing procedan de la misma ditribución \n (p='+str(p_value_test)+')')
    if overlap >0.85:
        print(f'Sin embargo, el solape entre distribuciones es del {overlap:.1%}.')
    else:
        print(f'Además, el solape entre distribuciones es del {overlap:.1%}.')
else:
    print('NO puede descartarse que la verosimilitud de frecuencia de los datos \nde training y de testing procedan de la misma ditribución \n (p='+str(p_value_test)+')')
    print(f'Y, además, el solape entre distribuciones es del {overlap:.1%}.')
    
# Calcular R2:
r2,a,b,c = cg.calcular_R2_nnb(CN_mat,lista_palabras,listas_train,listas_test)

# Hacemos una tabla para guardar los datos en excel:
header = ['Dataset', 'p_value(train)','p_value(own)','mean','st. dev.','Overlap','R2']
row_1 = ['TRAIN',p_value_train,p_value_train,mu_train,sigma_train,'NA','NA']
row_2 = ['TEST',p_value_test,p_value_test_own,mu_test,sigma_test,overlap,r2]
df_nnb = pd.DataFrame([row_1,row_2],columns=header)

# Guardamos las tablas en excel
import pandas as pd
from openpyxl import load_workbook
# Cargar el libro y la hoja
hoja_destino = 'list_length'
wb = load_workbook(archivo_salida)
ws = wb[hoja_destino]
dataframe = df_listlength
# Escribir datos
for i, fila in enumerate(dataframe.values, start=2 ):
    for j, valor in enumerate(fila, start=1):
        ws.cell(row=i, column=j, value=valor)
# Guardar el archivo
wb.save(archivo_salida)
# Cargar el libro y la hoja
hoja_destino = 'frequency_likelihood'
wb = load_workbook(archivo_salida)
ws = wb[hoja_destino]
dataframe = df_fll

# Escribir datos
for i, fila in enumerate(dataframe.values, start=2 ):
    for j, valor in enumerate(fila, start=1):
        ws.cell(row=i, column=j, value=valor)
# Guardar el archivo
wb.save(archivo_salida)        
# Cargar el libro y la hoja
hoja_destino = 'normalized_bigrams'
wb = load_workbook(archivo_salida)
ws = wb[hoja_destino]
dataframe = df_nnb

# Escribir datos
for i, fila in enumerate(dataframe.values, start=2 ):
    for j, valor in enumerate(fila, start=1):
        ws.cell(row=i, column=j, value=valor)

# Guardar el archivo
wb.save(archivo_salida)