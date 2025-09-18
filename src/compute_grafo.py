import os
import csv
import numpy as np
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities,modularity
import itertools
import matplotlib.pyplot as plt
import computeArticulo
import matplotlib
matplotlib.use('TkAgg')  # Usa el backend TkAgg
from scipy.stats import norm
import math
import random
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
from collections import defaultdict
from gtom import gtom
from gtom.gtom_calculator import GTOMCalc
import scipy.sparse as sprs
import seaborn as sns
import pylab as pl
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.metrics import davies_bouldin_score
from scipy.spatial.distance import squareform
from scipy.linalg import solve
import pandas as pd
from openpyxl import load_workbook


def guardar_matriz(matriz_pvalues, nombre_fichero):
    """
    Guarda la matriz de p_values y la lista de palabras en archivos de texto.
    
    Parámetros:
    - matriz_pvalues: matriz cuadrada de valores de p_value, donde cada valor representa el p_value para la hipótesis entre palabras.
    - lista_palabras: lista de palabras correspondiente a cada fila y columna de la matriz.
    - nombre_fichero_p: nombre del archivo donde se guardará la matriz de p_values.
    - nombre_fichero_w: nombre del archivo donde se guardará la lista de palabras.
    """
    # Obtener la ruta del directorio actual
    current_dir = os.getcwd()
    
    # Construir la ruta completa para el archivo de la matriz
    file_path_p = os.path.join(current_dir, '..', 'Data', nombre_fichero)
    # Guardar la matriz de p_values en un archivo de texto
    np.savetxt(file_path_p, matriz_pvalues, delimiter=',')

def guardar_lista_palabras(lista_palabras,nombre_fichero):
    current_directory = os.getcwd()
    file_path = os.path.join(current_directory, '..','Data',nombre_fichero)
    with open(file_path, 'w',encoding='utf-8') as file:
        for word in lista_palabras:
            file.write(word + '\n')

def cargar_TPM(nombre_fichero_TPM,nombre_fichero_lista):
    TPM = np.loadtxt(nombre_fichero_TPM, delimiter=',')
    # Carga la lista de palabras desde el fichero con la codificación adecuada
    with open(nombre_fichero_lista, 'r', encoding='utf-8') as file:  # O 'Windows-1252'
        lista_palabras = [line.strip() for line in file] 
    return TPM, lista_palabras

def cargar_matriz_pvalues(nombre_fichero_p = 'p_values_adir2.txt',nombre_fichero_w= 'palabras_adireccional.txt'):
    """ Carga la matriz almacenada en nombre_fichero.
    # Carga la lista de palabras que corresponde a cada fila y columna
    # La matriz será una matriz cuadrada de valores p_values. Cada valor Vi,j representa el p_value para rechazar 
    # la hipótesis de que la distribución de distancias entre la palabra i y la palabra j es aleatoria
    """
    # Obtener la ruta del directorio actual
    current_dir = os.getcwd()
    # Construir la ruta hacia el fichero
    file_path = current_dir+'\\Data\\'+nombre_fichero_p
    if 'src' in file_path:
        file_path = os.path.join(current_dir, '..', 'Data', nombre_fichero_p)
    p_values_saved = np.loadtxt(file_path, delimiter=',')
    # Especifica la ruta del fichero
    file_path = current_dir+'\\Data\\'+nombre_fichero_w
    if 'src' in file_path:
        file_path = os.path.join(current_dir, '..', 'Data', nombre_fichero_w)
    
    # Carga la lista de palabras desde el fichero con la codificación adecuada
    with open(file_path, 'r', encoding='utf-8') as file:  # O 'Windows-1252'
        lista_palabras = [line.strip() for line in file]
    return p_values_saved,lista_palabras

def normalizar_logaritmico(valores, rango_origen=(0.95, 1)):
    """
    Normaliza una serie de valores en el rango origen a un rango destino de forma logarítmica.
    
    Parámetros:
    valores (array-like): Lista o array de valores a normalizar.
    rango_origen (tuple): Rango de los valores originales (mínimo, máximo).
    rango_destino (tuple): Rango de los valores deseados (mínimo, máximo).
    
    Retorna:
    numpy.ndarray: Valores normalizados.
    """
    # Convertimos la lista de valores a un array de numpy
    valores = np.array(valores)
    
    # Paso 1: Escalar los valores al rango [1, 10] para el logaritmo (log base 10 funciona mejor en este rango)
    a, b = rango_origen  # a = 0.95, b = 1
    valores_escalados = (valores - a) / (b - a) * np.log(100)
    
    valores_normalizados = np.exp(valores_escalados)
    
    return valores_normalizados

def generar_matriz_adyacencia(matriz_pvalues,umbral_pvalue=0.95):
    """ 
    Genera una matriz de adyacencia en la que cada valor representa el peso de la unión entre dos nodos.
    Los valores nulos representan la ausencia de arista entre nodos.
    Parámetros: Valor mínimo para considerar un enlace como significativo (0.95)
    """
   
    # Poda las aristas no significativas:
    mat_ady = np.zeros(matriz_pvalues.shape)
    mat_ady[np.where(matriz_pvalues>umbral_pvalue)]=1
    # Normalizar el peso de las aristas de 1 a 100
    pesos = np.zeros(matriz_pvalues.shape)
    pesos[np.where(matriz_pvalues>umbral_pvalue)]=normalizar_logaritmico(matriz_pvalues[np.where(mat_ady==1)],
                                                                         rango_origen=(umbral_pvalue, 1))
    return pesos

def generar_grafo(lista_palabras,pesos,node_sizes = None):
    G = nx.Graph()

    # Añade nodos al grafo
    for name in lista_palabras:
        G.add_node(name)
    
    # Añade aristas al grafo basadas en la matriz de incidencia
    for i in range(pesos.shape[0]):
        for j in range(pesos.shape[1]):
            if pesos[i, j] != 0:
                G.add_edge(lista_palabras[i], lista_palabras[j],weight =int(np.round( pesos[i,j])))
    return G

def limpiar_grafo(G):
    # Identifica y elimina nodos con grado 0
    nodes_to_remove = [node for node, degree in dict(G.degree()).items() if degree == 0]
    G.remove_nodes_from(nodes_to_remove)
    return G

def calcular_comunidades(G):
    comms = greedy_modularity_communities(G,weight='weight',resolution=1.6)
    # Crear un diccionario para asignar colores a las comunidades
    color_map = {}
    colores_suaves = [
        "#E6E6FA",  # Lavanda
        "#ADD8E6",  # Celeste
        "#FFB6C1",  # Rosa claro
        "#98FF98",  # Menta
        "#FFFFE0",  # Amarillo pálido
        "#FFDAB9",  # Melocotón
        "#DDA0DD",  # Lila
        "#90EE90",  # Verde claro
        "#87CEEB",  # Azul cielo
        "#F08080",  # Coral claro
        "#F5F5DC",  # Beige
        "#AFEEEE",  # Turquesa claro
        "#E0B0FF",  # Lavanda pálido
        "#FFD1DC",  # Rosa pálido
        "#F5FFFA"   # Verde menta
    ]
    colors = itertools.cycle(colores_suaves)  # Puedes añadir más colores si es necesario
    for community, color in zip(comms, colors):
        for node in community:
            color_map[node] = color
    # Obtener los colores de los nodos
    node_colors = [color_map[node] for node in G.nodes]

    return G, comms, node_colors

def dibujar_grafo(G, a,b,c,node_sizes=[],node_colors='#87CEEB',lista_palabras = None,matriz=None,fs=8,initial = None,fijos=None,actual=None,adyacentes=None):
    # Supongamos que tienes un vector conocido con los tamaños de los nodos
    if len(node_sizes) == 0:
        node_sizes = np.random.rand(G.number_of_nodes()) * 1000  # Ejemplo de vector de tamaños

    # Añade o actualiza el tamaño de los nodos
    #for i, size in enumerate(node_sizes):
    #    G.nodes[lista_palabras[i]]['size'] = size
    tam_nodo=[500,5000]
    len_edge=[a,b]
    k_edge=[1000,1000]
    width_edge=[1,20]
    len_unc = c
    L = computeArticulo.normalizar_longitudes(G,len_edge[0],len_edge[1],len_unc)
    plt.ion()
    plt.figure(figsize=(12, 12))
    if initial is None:
        pos = nx.kamada_kawai_layout(G,dist = L,pos=initial)
    else:
        pos = initial
    #pos = nx.spring_layout(G, weight='weight',k=0.5)
    
    nx.draw(G, pos, with_labels=False, node_size=node_sizes, node_color=node_colors, 
        font_size=10, font_color='black', font_weight='bold', edge_color='gray',alpha = 0.6)
    # Dibujar labels en las aristas

    edge_labels = nx.get_edge_attributes(G, 'label')  # Obtener los labels
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='black',font_size=fs,
                                 bbox=dict(facecolor='none', edgecolor='none', alpha=0))
    # Obtener las etiquetas de los nodos
    node_labels = nx.get_node_attributes(G, 'label')

    # Dibujar las etiquetas de los nodos
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=fs, font_color='black')
    if lista_palabras is not None:
        R = 1.2*max([pos[p][0]**2+pos[p][1]**2 for p in pos])
        nodos_ausentes = [p for p in lista_palabras if p not in G.nodes]
        colors = ['#E6E6FA' for _ in nodos_ausentes]
        R_v = [0.1*np.mod(ix,4)+R for ix in range(len(nodos_ausentes)) ]
        theta = [i*(2*np.pi/len(nodos_ausentes)) for i in range(len(nodos_ausentes))]
        pos_ausentes = [R_v[ix]*np.asarray([np.cos(t),np.sin(t)]) for ix,t in enumerate(theta)]
        pos_ausentes_dict = dict(zip(nodos_ausentes,pos_ausentes))
        A = nx.Graph()
        for n in nodos_ausentes:
            ix = lista_palabras.index(n)+1
            pd = str(round(100*matriz[0,ix],1))
            label = n+'\n'+pd
            A.add_node(n,label=label)
        nx.draw(A,pos_ausentes_dict,node_color=colors, with_labels = False)
        ausentes_labels = nx.get_node_attributes(A, 'label')
        nx.draw_networkx_labels(A, pos_ausentes_dict,labels=ausentes_labels, font_size=8, 
                                font_color='black')
    if actual is not None:
        lista_palabras = list(G.nodes)
        nx.draw_networkx_nodes(G, pos,
                               nodelist=[actual],
                               node_size=node_sizes[lista_palabras.index(actual)],
                               node_color=node_colors[lista_palabras.index(actual)],
                               edgecolors='red',
                               linewidths=3)
        for e in G.edges:
            if (e[0] == actual):
                
                nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='black',font_size=fs,
                                 bbox=dict(facecolor='none', edgecolor='none', alpha=0))
                

    plt.title('Grafo Adireccional')
    plt.show()
    return pos

def guardar_listas_en_csv(listas, nombre_archivo):
    current_dir = os.getcwd()
    ruta_archivo = os.path.join(current_dir, '..', 'Data', nombre_archivo)
    
    # Guardar la lista de listas en un archivo CSV
    with open(ruta_archivo, mode='w', encoding='utf-8', newline='') as archivo_csv:
        escritor = csv.writer(archivo_csv)
        escritor.writerows(listas)  # Escribir todas las listas como filas en el CSV


def cargar_lista_de_listas(name_file='listas_de_palabras_ROPA.txt'):
    # Nombre del archivo CSV
    # Especifica la ruta del fichero
    # Obtener la ruta del directorio actual
    current_dir = os.getcwd()
    nombre_archivo = os.path.join(current_dir, '..', 'Data', name_file)
    nombre_archivo = 'g:\\Mi unidad\\02 - PROYECTOS\\10 GraphGen\\Data\\'+name_file
    # Inicializar una lista para almacenar los datos
    lista_de_listas = []

    # Leer el archivo CSV
    with open(nombre_archivo, mode='r', encoding='utf-8') as archivo_csv:
        lector = csv.reader(archivo_csv)
        for fila in lector:
            lista_de_listas.append(fila)
    return lista_de_listas

def identificar_agotamiento_comunidad(comms,mencionadas = None):
    comm = -1 
    if mencionadas is not None:
        palabra = mencionadas[-1]
    else:
        return -1,-1
    for i, conjunto in enumerate(comms):
        if palabra in conjunto:
            comm = i
    if comm == -1:
        return -1,1    
    # Contar cuántas palabras de la lista están en el conjunto actual
    count = sum([1 for palabra in mencionadas if palabra in comms[comm]])
    return comm, count
      
def matriz_agotamiento_comunidades(comms,listas):
    # Vamos a calcular el nivel de agotamiento de la comunidad para cada palabra:
    # El valor Vi,j muestra el porcentaje de la comunidad que ha sido mencionado en la lista
    # i y hasta la palabra j incluida. Si la palabra no pertenece a ninguna comunidad el 
    # porcentaje de agotamiento es 1.

    
    # Determinar la longitud máxima de las listas
    max_length = max(len(sublista) for sublista in listas)
    lista_abs = list()  # Lista de listas. Cada elemento es una lista de cuantos 
                    # elementos de la comunidad se han mencionado hasta el momento incluyendo la palabra actual
    lista_pct = list()
    for palabras in listas:
        lista_menciones = list()
        lista_menciones_pct = list()
        for palabra in palabras:
            mencionadas = palabras[0:palabras.index(palabra)+1]
            com, count = identificar_agotamiento_comunidad(comms,mencionadas)
            lista_menciones.append(count)
            if com != -1:
                 lista_menciones_pct.append(count/len(comms[com]))
            else:
                 lista_menciones_pct.append(1)
            
        lista_abs.append(lista_menciones)
        lista_pct.append(lista_menciones_pct)
    # Rellenar con ceros hasta el tamaño máximo
    mat_pct = -1*np.ones((680,max_length))
    for ix,pcts in enumerate(lista_pct):
        mat_pct[ix,0:len(pcts)]=pcts
    return mat_pct

def matriz_continuidad_comunidad(comms,listas):
    # La matriz tendrá un 1 si la siguiente palabra pertenece a la misma comunidad y un cero si no.
    # Determinar la longitud máxima de las listas
    max_length = max(len(sublista) for sublista in listas)
    resultados = []

    # Recorrer cada lista de palabras
    for palabras in listas:
        resultado = []
        for i in range(len(palabras) - 1):
            # Comprobar si la palabra actual y la siguiente están en algún frozenset
            actual = palabras[i]
            siguiente = palabras[i + 1]

            # Verificar en qué frozenset están
            actual_en_frozenset = any(actual in fs for fs in comms)
            siguiente_en_frozenset = any(siguiente in fs for fs in comms)

            if actual_en_frozenset and siguiente_en_frozenset:
                # Comprobar si pertenecen al mismo frozenset
                if len([1 for fs in comms if (actual in fs) & (siguiente in fs)])==1:
                    resultado.append(1)
                else:
                    resultado.append(0)
            else:
                resultado.append(0)

        # Añadir un 0 al final si la lista tiene solo un elemento
        if len(palabras) == 1:
            resultado.append(0)

        resultados.append(resultado)
    mat_res = 0*np.ones((680,max_length))
    for ix,ress in enumerate(resultados):
        mat_res[ix,0:len(ress)]=ress
    return mat_res

def grafica_agotamiento_continuidad(agotamiento,continuidad):
    y = list()    
    eje_x = np.arange(0.025,1,0.1)
    for x in eje_x:
        # Posiciones de las palabras que cumplen el agotamiento de comunidad
        indices = np.where(abs(agotamiento-x)<=0.05)
        # Zero si la siguiente palabra no es de la comunidad
        # Uno si la siguientes palabra es de la comunidad
        valores = continuidad[indices]
        y.append(np.mean(valores))
    plt.ion()
    plt.figure()
    plt.plot(eje_x,y)
    plt.show()
    
def calcular_distancia_nodos(G):
    for edge in G.edges():
        G[edge[0]][edge[1]]['dist']=1/G[edge[0]][edge[1]]['weight']
    return G

def distancia_entre_palabras(p1,p2,G,distancia_desconectado=1):
    nodos = G.nodes()
    distancia = 1
    if (p1 in nodos) & (p2 in nodos):
        try:
            distancia = nx.shortest_path_length(G, source=p1, target=p2, weight='dist')
        except:
            distancia = distancia_desconectado
    return distancia

def distancia_entre_palabras_conexo(p1,p2,G,distancia_desconectado=1):
    nodos = G.nodes()
    edges = G.edges()
    distancia = 1
    if (p1,p2) in edges:
        distancia = 1
    else:
        distancia = None
    return distancia

def distancia_entre_palabras_comunidades(p1,p2,comms):
    distancia = None
    for com in comms:
        if (p1 in com) & (p2 in com):
            distancia = 1
            return distancia
    return distancia            

def calcular_matriz_general_pesos(G,lista_palabras,distancia_desconectado=1,tipo = 'INCONEXO',comms=None):
    mat_dist=np.zeros((len(lista_palabras),len(lista_palabras)))
    for fila,p1 in enumerate(lista_palabras):
        resto = lista_palabras[fila+1:]
        for p2 in resto:
            columna = lista_palabras.index(p2)
            if tipo == 'INCONEXO':
                distancia = distancia_entre_palabras(p1,p2,G,distancia_desconectado)
                mat_dist[fila,columna]=1/distancia
                mat_dist[columna,fila]=1/distancia
            elif tipo == 'CONEXO':
                distancia = distancia_entre_palabras_conexo(p1,p2,G,distancia_desconectado)
                if distancia == 1:
                    mat_dist[fila,columna]=1/distancia
                    mat_dist[columna,fila]=1/distancia
                else:
                    mat_dist[fila,columna]=0
                    mat_dist[columna,fila]=0
            elif tipo == 'COMUNIDADES':
                distancia = distancia_entre_palabras_comunidades(p1,p2,comms)
                if distancia == 1:
                    mat_dist[fila,columna]=1/distancia
                    mat_dist[columna,fila]=1/distancia
                else:
                    mat_dist[fila,columna]=0
                    mat_dist[columna,fila]=0
    return mat_dist
        
def calcular_probabilidad_base(mat_pesos,mencionadas,lista_palabras,disponibilidad,comms,k):
    # Si solo se ha mencionado una, la probabilidad viene de la disponibilidad
    
    if len(mencionadas) <= 2:
        siguiente = mencionadas[-1]
        ix_siguiente = lista_palabras.index(siguiente)
        verosimilitud = disponibilidad[ix_siguiente] / np.sum(disponibilidad)
    else:
        # Identifico las palabras actual (última dicha) y
        # siguiente (la que se va a decir)
        actual = mencionadas[-2]
        siguiente = mencionadas[-1]
        ix_actual = lista_palabras.index(actual)
        ix_siguiente = lista_palabras.index(siguiente)
        # Copio el vector de pesos del grafo y el de disponibilidad
        vector_pesos = mat_pesos.copy()[ix_actual,:]
        vector_disponibilidad = disponibilidad.copy()
        # Estas lineas sirven para simular que la elección de la palabra es aleatoria entre las que quedan
        #vector_pesos = np.ones(vector_pesos.shape)
        #vector_pesos[ix_actual]=0
               
        # Eliminamos el peso de las palabras ya mencionadas
        mask = np.isin(lista_palabras,mencionadas[0:-1])
        indices = np.where(mask)
        vector_pesos[indices]=0
        vector_disponibilidad[indices]=0
       
        puntos_agg = (1+k*vector_pesos)*vector_disponibilidad
        
        prob_agg = puntos_agg/np.sum(puntos_agg)
        verosimilitud = prob_agg[ix_siguiente]
        
    return verosimilitud                 

def calcular_vector_probabilidad(mat_pesos,mencionadas,lista_palabras,disponibilidad,k):
    # Si solo se ha mencionado una, la probabilidad viene de la disponibilidad
    if len(mencionadas) == 0:
        prob_agg = disponibilidad / np.sum(disponibilidad)
    elif len(mencionadas)<=2:
        prob_agg = disponibilidad / np.sum(disponibilidad)
        # Eliminamos el peso de las palabras ya mencionadas
        mask = np.isin(lista_palabras,mencionadas[0:-1])
        indices = np.where(mask)
        prob_agg[indices]=0
    else:
        # Identifico las palabras actual (última dicha) y
        # siguiente (la que se va a decir)
        actual = mencionadas[-2]
        ix_actual = lista_palabras.index(actual)
        
        # Copio el vector de pesos del grafo y el de disponibilidad
        vector_pesos = mat_pesos.copy()[ix_actual,:]
        vector_disponibilidad = disponibilidad.copy()
        # Estas lineas sirven para simular que la elección de la palabra es aleatoria entre las que quedan
        #vector_pesos = np.ones(vector_pesos.shape)
        #vector_pesos[ix_actual]=0
        
        
        # Eliminamos el peso de las palabras ya mencionadas
        mask = np.isin(lista_palabras,mencionadas[0:-1])
        indices = np.where(mask)
        vector_pesos[indices]=0
        vector_disponibilidad[indices]=0

        puntos_agg = (1+k*vector_pesos)*vector_disponibilidad
        
        prob_agg = puntos_agg/np.sum(puntos_agg)
    return prob_agg
    
def calcular_distribucion_longitud(listas):
    n_pal=list()
    for l in listas:
        n_pal.append(len(l))
    mu = np.mean(np.array(n_pal))  # Media de las longitudes
    sigma = np.std(np.array(n_pal))  # Desviación estándar de las longitudes
    # Definir la distribución normal con los parámetros obtenidos
    dist = norm(loc=mu, scale=sigma) 
    return dist
    
def evaluar_listas(listas,dist,mat_pesos,lista_palabras,disponibilidad,comms,k):
    vero=list()
    geom=list()
    for lista in listas:
        pr=list()
        for i in range(1,1+len(lista)):
            mencionadas = lista[0:i]
            aux = calcular_probabilidad_base(mat_pesos,mencionadas,
                                                 lista_palabras,disponibilidad,comms,k)
            pr.append(aux)
        vero_base = -np.log10(dist.pdf(len(lista))*np.prod(np.array(pr)))
        valores = np.array(pr)
        vero_geom =  (np.prod(valores) ** (1 / len(valores)))**dist.mean()*dist.pdf(len(lista))
        vero.append(vero_base)
        geom.append(-np.log10(vero_geom))
        
    print("Yo no debería estar aqui")
    return vero,geom

def calcular_disponibilidad(listas,lista_palabras):
    # Calcular la cantidad máxima de posiciones (longitud de la lista más larga)
    max_posicion = max(len(lista) for lista in listas)
    coef = np.array([math.exp(-2.3*((i)/(max_posicion))) for i in range(max_posicion)])
    # Crear una matriz de ceros con forma (número de palabras, número máximo de posiciones)
    matriz = np.zeros((len(lista_palabras), max_posicion), dtype=int)
    
    # Contar cuántas veces aparece cada palabra en cada posición
    for lista in listas:
        for posicion, palabra in enumerate(lista):
            indice_fila = lista_palabras.index(palabra)
            matriz[indice_fila][posicion] += 1
    disp = np.dot(matriz,coef)
    return disp
 
def calcular_frecuencia_relativa(listas,lista_palabras):
    nTokens = sum([len(l) for l in listas])
    frec = list()
    for p in lista_palabras:
        frec.append(sum([1 for l in listas if p in l])/nTokens)
    return np.array(frec)

def calcular_aparicion(listas,lista_palabras):
    nInf = len(listas)
    aparicion = list()
    for p in lista_palabras:
        aparicion.append(sum([1 for l in listas if p in l])/nInf)
    return np.array(aparicion)
        
def ordenar_lista_palabras(lista_palabras,disponibilidad):
    # Lista de palabras y valores asociados
    palabras =lista_palabras
    valores = disponibilidad

    # Combina palabras con valores en tuplas
    combinado = list(zip(palabras, valores))

    # Ordena por el segundo elemento de las tuplas (valores) en orden descendente
    combinado_ordenado = sorted(combinado, key=lambda x: x[1], reverse=True)

    # Extrae las palabras ordenadas
    palabras_ordenadas = [palabra for palabra, valor in combinado_ordenado]

    # Extrae los valores ordenados (opcional)
    valores_ordenados = np.array([valor for palabra, valor in combinado_ordenado])
    return palabras_ordenadas, valores_ordenados

def generar_lista(dist,lista_palabras,disponibilidad,mat_pesos,k):
    # Elegimos el número de palabras
    n_palabras = int(round(dist.rvs()))
    mencionadas = []
    while len(mencionadas)<n_palabras:
        probabilidad = calcular_vector_probabilidad(mat_pesos,mencionadas+['dummy'],lista_palabras,disponibilidad,k)
        nueva_palabra =  random.choices(lista_palabras,probabilidad)
        mencionadas = mencionadas+nueva_palabra  
    return mencionadas    

def dibujar_verosimilitud(vero,max,width):
    edges = np.arange(0.5,max,width)
    centers = edges[0:-1]+0.5*width
    a,b = np.histogram(vero,bins=edges)
    plt.plot(centers,a)

def explorar_edges_mas_menos(geom_ref,subidas,bajadas,mat_pesos_ref,lista_palabras,listas,distribucion,disponibilidad,comms,A,B,primera,sub_listas):
    # Exploramos todos los edges de la lista de subidas y de bajadas
    subidas_temp = list()
    bajadas_temp = list()
    
    for i_edge,edge in enumerate(subidas):
        mat = mat_pesos_ref.copy()
        p1 = edge[0]
        p2 = edge[1]
        print(p1+p2)
        fila = lista_palabras.index(p1)
        columna = lista_palabras.index(p2)
        nuevo_valor = np.max([1,mat_pesos_ref[fila,columna] +1])
        mat[fila,columna] = nuevo_valor
        mat[columna,fila] = nuevo_valor
        #vero,geom = np.array(evaluar_listas(listas,distribucion,mat,
        #                        lista_palabras,disponibilidad,comms,1))
        #geom_mejorado = evaluar_listas_2(listas,lista_palabras,disponibilidad,
        #                 mat,A,B,distribucion)
        geom_mejorado_list = list()
        for l in sub_listas:
            aux_listas = [listas[a] for a in l]
            geom_mejorado_list.append(evaluar_listas_2(aux_listas,lista_palabras,disponibilidad,mat,A,B,distribucion))

        print("Analizando edge " +str(i_edge) + 'de' + str(len(subidas))+'.')
        #print("La referencia es:")
        #print(geom_ref)
        #print("El valor mejorado para este edge es:")
        #print(geom_mejorado)
        aux = [a < b for a, b in zip(geom_mejorado_list, geom_ref)]
        print(geom_ref)
        print(geom_mejorado_list)
        if all(a < b for a, b in zip(geom_mejorado_list, geom_ref)):
            print("Añadimos"+ p1+p2 + ' a la lista de subidas temporal')
            subidas_temp.append(edge)
            if primera:
                bajadas.remove(edge)
    for i_edge, edge in enumerate(bajadas):
        primera = False
        mat = mat_pesos_ref.copy()
        p1 = edge[0]
        p2 = edge[1]
        print(p1+p2)
        fila = lista_palabras.index(p1)
        columna = lista_palabras.index(p2)
        nuevo_valor = np.max([0,mat_pesos_ref[fila,columna] -1])
        #if nuevo_valor == 0:
        #    nuevo_valor=1
        mat[fila,columna] = nuevo_valor
        mat[columna,fila] = nuevo_valor
        #vero,geom = np.array(evaluar_listas(listas,distribucion,mat,
        #                    lista_palabras,disponibilidad,comms,1))
        #geom_mejorado = evaluar_listas_2(listas,lista_palabras,disponibilidad,
        #                 mat,A,B,distribucion)
        geom_mejorado_list = list()
        for l in sub_listas:
            aux_listas = [listas[a] for a in l]
            geom_mejorado_list.append(evaluar_listas_2(aux_listas,lista_palabras,disponibilidad,mat,A,B,distribucion))

        print("Analizando edge " +str(i_edge) + 'de' + str(len(bajadas))+'.')
        #print("La referencia es:")
        #print(geom_ref)
        #print("El valor mejorado es:")
        #print(geom_mejorado)
        if all(a > b for a, b in zip(geom_mejorado_list, geom_ref)):
            print("Añadimos"+ p1+p2 + ' a la lista de bajadas temporal')
            bajadas_temp.append(edge)
    return subidas_temp, bajadas_temp  

def incluir_mejoras_mat_pesos(subidas,bajadas,lista_palabras,mat_pesos_ref):
    mat = mat_pesos_ref.copy()
    for edge in subidas:
        p1 = edge[0]
        p2 = edge[1]
        fila = lista_palabras.index(p1)
        columna = lista_palabras.index(p2)
        nuevo_valor = np.max([1,mat_pesos_ref[fila,columna] +1])
        mat[fila,columna] = nuevo_valor
        mat[columna,fila] = nuevo_valor
    for edge in bajadas:
        p1 = edge[0]
        p2 = edge[1]
        fila = lista_palabras.index(p1)
        columna = lista_palabras.index(p2)
        nuevo_valor = np.max([0,mat_pesos_ref[fila,columna] -1])
        mat[fila,columna] = nuevo_valor
        mat[columna,fila] = nuevo_valor
    return mat

def evaluar_listas_2(listas,lista_palabras_ord,disponibilidad_ord,matriz_pesos,A,B,distribucion):
    matriz_transicion = generar_matriz_transicion(lista_palabras_ord,disponibilidad_ord,
                                                    matriz_pesos,param_salto=(A,B))
    geom = list()
    for lista in listas:
        probs = calcular_verosimilitud_lista(lista_palabras_ord,lista,matriz_transicion)
        geom_mean = (np.prod(probs) ** (1 / len(probs)))**distribucion.mean()*distribucion.pdf(len(lista))
        geom.append(-np.log10(geom_mean))
    return np.nanmean(geom)

def evaluar_listas_ART(listas,lista_palabras_ord,disponibilidad_ord,matriz_pesos,A,B,tipo):
    if tipo == 'SINSALTO':
        matriz_transicion = matriz_pesos
    else:
        matriz_transicion = generar_matriz_transicion(lista_palabras_ord,disponibilidad_ord,
                                                    matriz_pesos,param_salto=(A,B))
    nll_lista = list()
    for lista in listas:
        if tipo == 'SINSALTO':
            probs = calcular_verosimilitud_lista_SINSALTO(lista_palabras_ord,lista,matriz_transicion,disponibilidad_ord)
        else:
            probs = calcular_verosimilitud_lista(lista_palabras_ord,lista,matriz_transicion)
        nll_lista.append(-np.sum(np.log(probs)))
    return nll_lista

def optimizar_matriz_pesos(G,mat_pesos,lista_palabras,listas,distribucion,disponibilidad,comms,v_ref,A,B):
    # Elegimos la separacion de las listas al azar:
    n_sublistas = 1
    sub_listas=list()
    n_listas = len(listas)
    indices = list(range(n_listas))
    random.shuffle(indices)
    tam_sub_lista = int(round(n_listas/n_sublistas))
    for i in range(n_sublistas-1):
        sub_listas.append(indices[i*tam_sub_lista:(i+1)*tam_sub_lista])
    sub_listas.append(indices[(n_sublistas-1)*tam_sub_lista:])
    
        
    # Construimos la matriz de referencia inicializada en v_ref
    if type(v_ref)!= int:
        mat_pesos_ref=v_ref.copy()
    else:
        mat_pesos_ref = np.zeros(mat_pesos.shape)
        for edge in G.edges:
            p1 = edge[0]
            p2 = edge[1]
            fila = lista_palabras.index(p1)
            columna = lista_palabras.index(p2)
            numero = v_ref
            mat_pesos_ref[fila,columna]= numero
            mat_pesos_ref[columna,fila]= numero
    # Evaluamos la matriz de referencia
    geom_ref = evaluar_listas_2(listas,lista_palabras,disponibilidad,mat_pesos_ref,A,B,distribucion)
    #vero,geom = np.array(evaluar_listas(listas,distribucion,mat_pesos_ref,
    #                            lista_palabras,disponibilidad,comms,1))
    geom_ref_list = list()
    for l in sub_listas:
        aux_listas = [listas[a] for a in l]
        geom_ref_list.append(evaluar_listas_2(aux_listas,lista_palabras,disponibilidad,mat_pesos_ref,A,B,distribucion))
        
    #geom_ref = np.nanmean(geom)
    # Inicializamos la optimización
    subidas = list(G.edges())
    bajadas = list(G.edges())
    cont = True
    primera = True
    # Comienza el algoritmo
    while cont:
        print("La lista de subidas contiene:")
        print(len(subidas))
        print("La lista de bajadas contiene:")
        print(len(bajadas))
        subidas_temp, bajadas_temp = explorar_edges_mas_menos(geom_ref_list,subidas,bajadas,mat_pesos_ref,
                                                              lista_palabras,listas,distribucion,
                                                              disponibilidad,comms,A,B,primera,sub_listas)
        primera = False
        matriz_mejorada = incluir_mejoras_mat_pesos(subidas_temp,bajadas_temp,lista_palabras,mat_pesos_ref)
        #vero,geom = np.array(cg.evaluar_listas(listas,distribucion,matriz_mejorada,
        #                    lista_palabras,disponibilidad,comms,1))
        ref_new = evaluar_listas_2(listas,lista_palabras,disponibilidad,matriz_mejorada,A,B,distribucion)
        geom_ref_list = list()
        for l in sub_listas:
            aux_listas = [listas[a] for a in l]
            geom_ref_list.append(evaluar_listas_2(aux_listas,lista_palabras,disponibilidad,matriz_mejorada,A,B,distribucion))

        print("La referencia es:")
        print(geom_ref)
        print("El valor mejorado es:")
        print(ref_new)
        if ref_new>geom_ref-0.01:
            print("Abortamos la mejora")
            cont = False
        else:
            geom_ref = ref_new
            subidas = subidas_temp
            bajadas = bajadas_temp
            mat_pesos_ref = matriz_mejorada.copy()
    return matriz_mejorada
        
def generar_matriz_transicion(lista_palabras_ord,disponibilidad_ord,matriz_pesos_ajustada,param_salto = (0.5,5)):     
    ######################################
    #Vamos a construir matriz de transiciones:
    # Incluimos un estado de salto con probabilidad p
    # Inicializamos matrices:
    p_salto_vector = np.zeros((len(lista_palabras_ord),1))
    dist_salto = np.zeros((1,len(lista_palabras_ord)))
    transicion_interna = np.zeros((len(lista_palabras_ord),len(lista_palabras_ord)))
    pesos_ref = matriz_pesos_ajustada.copy()
    # Probabilidad de salto y distribución para el destino del salto:
    #p_salto = 0.05
    dist_ref = disponibilidad_ord.copy()
    # Cogemos el vector de pesos de la palabra ix:
    for ix in range(len(lista_palabras_ord)):
        vector_pesos = pesos_ref[ix,:]
        # Calculamos peso_total para la normalización
        peso_total = sum(vector_pesos)
        # Si la suma es cero (el nodo no tiene enlaces), la probabilidad de salto es 1
        if sum(vector_pesos) == 0:
            p_salto_vector[ix,0] = 1
            vector_probs = vector_pesos
        # Si no, la probabilidad de salto es p_salto y la suma de probabilidades del
        # resto de estados es (1-p_palto)
        else:
            numero_vecinos = sum([1 for p in vector_pesos if p>0])
            A,B = param_salto
            if B is not None:
                p_salto = 1-A*numero_vecinos/(B+numero_vecinos)
            else:
                p_salto = A[ix]
            #p_salto = 1
            p_salto_vector[ix,0] = p_salto
            vector_probs = (1-p_salto) * vector_pesos / peso_total
        transicion_interna[ix,:] = vector_probs

    # Fijamos la probabilidad del nodo de destino del salto:
    # Se permite saltar a nodos ya visitados
    dist_salto[0,:] = dist_ref / np.sum(dist_ref)

    # Montar la matriz
    bottom = np.hstack((p_salto_vector,transicion_interna))
    top = np.hstack((np.zeros((1,1)),dist_salto))
    matriz_transicion = np.vstack((top,bottom))
    return matriz_transicion    
                
def calcular_verosimilitud_lista(lista_palabras_ord,lista,matriz_transicion):
    # Vamos a calcular la verosimilitud de una lista:
    # Necesitamos saber cuantos estados de salto hay:
    for i in range(matriz_transicion.shape[0]):
        if np.sum(matriz_transicion[0:i,0:i])>0:
            n_saltos = i-1
            break
    # Los primeros elementos son los saltos. El último (de los primeros) es el general
    ## Cogemos solo las palabras de la lista (más los salto)
    indices = np.array(list(range(n_saltos-1, -1, -1))+[lista_palabras_ord.index(p) + n_saltos for p in lista])
    matriz_lista = matriz_transicion[indices,:][:,indices]
    # Vamos a calcular la probabilidad de la transición n a n+1
    probs = np.ones((len(lista),))
    for n in range(len(lista)): # n=0 sería la primera transición (de salto a la primera)
        # Tenemos que formar las matrices Q y R
        Q = matriz_lista[0:n+n_saltos,:][:,0:n+n_saltos]
        R = matriz_lista[0:n+n_saltos,:][:,n+n_saltos:]
        try:
            E = np.linalg.inv(np.identity(n+n_saltos)-Q)
            probs[n]=np.dot(E[n+n_saltos-1,:],R[:,0])
        except:
            probs[n] = 0
    return probs

def calcular_verosimilitud_lista_SINSALTO(lista_palabras_ord,lista,matriz_transicion,disp):
    # Vamos a calcular la verosimilitud de una lista:
    # Calculamos la probabilidad de la primera palabra
    disp_prob = disp/np.sum(disp)
    ix_primera = lista_palabras_ord.index(lista[0])
    

    ## Cogemos solo las palabras de la lista (SIN el salto porque NO TIENE)
    indices = np.array([lista_palabras_ord.index(p) for p in lista])
    matriz_lista = matriz_transicion[indices,:][:,indices]
    # Vamos a calcular la probabilidad de la transición n a n+1
    probs = np.ones((len(lista),))
    probs[0]=disp_prob[ix_primera]
    for n in range(1,len(lista)): # n=0 sería la primera transición (de salto a la primera)
        # Tenemos que formar las matrices Q y R
        Q = matriz_lista[0:n,:][:,0:n]
        R = matriz_lista[0:n,:][:,n:]
        
        E = np.linalg.inv(np.identity(n)-Q)
        probs[n]=np.dot(E[n-1,:],R[:,0])
    return probs

def calcular_probabilidad_salto(matriz_pesos,lista,lista_palabras_ord):
    # Tomamos la primera palabra y obtenemos su posicion:
    p_salto_lista = list()
    for ix_palabra in range(len(lista)):
        palabra = lista[ix_palabra]
        ix = lista_palabras_ord.index(palabra)
        # Calculamos los vecinos y sus pesos:
        vecinos = [lista_palabras_ord[jx] for jx in np.where(matriz_pesos[ix,:]>0)[0]]
        peso_vecinos = np.array([matriz_pesos[ix,jx] for jx in np.where(matriz_pesos[ix,:]>0)[0]])
        
        vecinos_visitados = [v for v in vecinos if v in lista[0:ix_palabra]]
        peso_vecinos_visitados = np.array([p for jx,p in enumerate(peso_vecinos) if vecinos[jx] in vecinos_visitados])
        
        p_salto_max = 0.95
        p_salto_min = 0.05
        p_salto_h = 15
        kp = 1
        p_salto_pte = -kp / 2 * p_salto_h
        b = (1 + kp) / 2
        peso_restante = np.sum(peso_vecinos)-np.sum(peso_vecinos_visitados)
        p_salto = np.max([p_salto_min,np.min([p_salto_pte * peso_restante + b,p_salto_max])])
        p_salto_lista.append(p_salto)
    return p_salto_lista

def ajustar_probabilidad_salto(listas,G):
    # Matriz de vecinos
    listas_vecinos = list()
    listas_nvecinos = list()
    listas_vecinos_mencionados = list()
    listas_nvecinos_m = list()
    listas_pvecinos = list()
    listas_pvecinos_m = list()
    for l in listas:
        l_vecinos = list()
        l_nvecinos = list()
        l_vecinos_m = list()
        l_nvecinos_m = list()
        l_pvecinos = list()
        l_pvecinos_m = list()
        for ix,p in enumerate(l):
            mencionados = l[0:ix]
            if p in list(G.nodes):
                vecinos = list(G.neighbors(p))
                pesos_vecinos = [G[p][p2]['weight'] for p2 in vecinos]
                vecinos_mencionados =[v for v in vecinos if v in mencionados]
                pesos_vecinos_mencionados = [G[p][p2]['weight'] for p2 in vecinos_mencionados]
                
            else:
                vecinos = []
                vecinos_mencionados=[]
                pesos_vecinos = []
                pesos_vecinos_mencionados=[]
            l_vecinos.append(vecinos)
            l_vecinos_m.append(vecinos_mencionados)
            l_nvecinos.append(len(vecinos))
            l_nvecinos_m.append(len(vecinos_mencionados))
            l_pvecinos.append(pesos_vecinos)
            l_pvecinos_m.append(pesos_vecinos_mencionados)
        listas_vecinos.append(l_vecinos)
        listas_nvecinos.append(l_nvecinos)
        listas_vecinos_mencionados.append(l_vecinos_m)
        listas_nvecinos_m.append(l_nvecinos_m)
        listas_pvecinos.append(l_pvecinos)
        listas_pvecinos_m.append(l_pvecinos_m)
        
    # Matriz de continuidad
    listas_cont = list()
    for l in listas:
        l_cont = list()
        for ix,p_actual in enumerate(l[0:-1]):
            p_siguiente = l[ix+1]
            if (p_actual,p_siguiente) in G.edges:
                l_cont.append(1)
            else:
                l_cont.append(0)
        l_cont.append(0)
        listas_cont.append(l_cont)
        
    p_list = list()
    x_list =list()
    for nv_min in range(20):
        cont = 0
        total = 0
        for l_c,l_nv in zip(listas_cont,listas_nvecinos):
            l_c_v = [v for ix, v in enumerate(l_c) if l_nv[ix]==nv_min]
            cont = cont + sum(l_c_v)
            total =total + len(l_c_v)
        if total > 0:
            p_list.append(cont/total)
            x_list.append(nv_min)
            
    x_data = np.array(x_list)
    y_data = np.array(p_list)
    # Ajustar la curva
    popt, pcov = curve_fit(modelo, x_data, y_data, p0=[0.5, 5])  # p0 son los valores iniciales
    A,B = popt
    #plt.figure()
    #plt.plot(x_data,y_data)
    #plt.plot(x_data,modelo(x_data,A,B))
    return A,B

def ajustar_probabilidad_salto_2(listas,G,lista_palabras_ord):
    # Calcular vector de salto optimo:
    # Inicializamos dos vectores
    # Vecino: contador de cuantas veces vamos a un vecino desde cada palabra
    # Salto: contador de cuantas veces vamos a un NO vecino desde cada palabra
    vecino = np.zeros((len(lista_palabras_ord),1))
    salto = np.zeros((len(lista_palabras_ord),1))
    # Recorremos todas las listas. Sumamos uno a vecino si la siguiente palabra 
    # esta en la lista de vecinos o a salto si la siguiente palabra no está en la lista de vecinos
    for l in listas:
        for ix,actual in enumerate(l[0:-1]):
            ix_actual = lista_palabras_ord.index(actual)
            if actual in G.nodes:
                vecinos = list(G.neighbors(actual))
            else:
                vecinos = []
            siguiente = l[ix+1]
            if siguiente in vecinos:
                vecino[ix_actual]+=1
            else:
                salto[ix_actual]+=1
    # Calculamos el porcentaje de veces que damos SALTO
    pct=list()
    for s,v in zip(salto,vecino):
        t = s+v
        # Si los dos contadores estan a cero (las palabras que solo han aparecido al final)
        if t==0:
            # Entonces la probabilidad de salto es del 100%
            pct.append(1)
        else:
            # Si se ha dado alguna vez, la probabilidad de salto es la proporción entre saltos
            # y el total
            pct.append(s[0]/t[0])
    return np.array(pct)

def calcular_destino_salto(lista_palabras_ord,listas,G):
    # Calcular vector de salto optimo:
    tras_salto = np.zeros((len(lista_palabras_ord),1))
    for l in listas:
        for ix,actual in enumerate(l):
            ix_actual = lista_palabras_ord.index(actual)
            if ix ==0:
                tras_salto[ix_actual]+=1
            else:
                previa = l[ix-1]
                if previa not in G.nodes():
                    vecinos = []
                else:
                    vecinos = list(G.neighbors(previa))
                if actual not in vecinos:
                    tras_salto[ix_actual]+=1
    new_disp = np.array(tras_salto).ravel()
    return new_disp
    
def modelo(x, A, B):
    return A * x / (B + x)

import numpy as np

def generar_secuencia(matriz_transicion, longitud,lista_palabras_ord):
    # Asegurarse de que la matriz de transición sea una matriz de probabilidad válida
    if not np.all(np.isclose(matriz_transicion.sum(axis=1), 1)):
        raise ValueError("La matriz de transición no es válida. Las filas deben sumar 1.")

    # Inicializar la secuencia con el estado inicial
    secuencia = [0]
    palabras = []
    # Inicializar contador de revisitas (para saltar si estamos atascados)
    revisitas = 0
    while len(palabras) < longitud:
    # Generar la secuencia de estados
        estado_actual = secuencia[-1]
        if revisitas<50:
            # Generar un nuevo estado basado en las probabilidades de transición
            siguiente_estado = np.random.choice(
                range(matriz_transicion.shape[0]),
                p=matriz_transicion[estado_actual]
            )
        else:
            print('SALTO NO PREVISTO')
            siguiente_estado = 0
            revisitas = 0
        if siguiente_estado not in secuencia:
            siguiente_palabra = lista_palabras_ord[siguiente_estado-1]
            palabras.append(siguiente_palabra)
        else:
            # Si ya hemos estado aumentamos el contador
            revisitas +=1
        secuencia.append(siguiente_estado)

    return palabras

def getCdfRandom(listas,pal1,pal2):
    # Calculamos cual es la distribucion de distancias aleatoria para las 
    # palabras pal1 y pal2 considerando la lista de listas.
    def getProbAleatoria(nW):
        # Calcula la probabilidad de cada una de las distancias para cada 
        # longitud de lista
        # nW es una lista con el número de palabras en cada lista
        #####################################################
        # Calcula el número de informantes
        nInf = len(nW)
        # Calcula la distancia máxima a la que podrán estar dos palabras
        # (primera y ultima de la lista más larga) 
        distMax=max(nW)-1
        # Inicializa el vector de probabilidad
        p=np.zeros((nInf,distMax))
        # Para cada lista (o número de palabras en esa lista)
        for ix,w in enumerate(nW):
            # Para cada distancia posible
            for jx,d in enumerate(range(1,w)):
                # Calculamos la probabilidad Pi,j de que en la lista i, 
                # dos palabras esten a distancia j
                # Dividimos entre el nInformantes para normalizar
                p[ix,jx]=2*(w-d)/(nInf*w*(w-1))
        # La probabilidad de dos palabras de estar a cada distancia 
        # considerando todas las listas es la suma de probabilidades de 
        # cada lista. Añadimos el cero por completar
        padd=[0]+list(np.sum(p,axis=0))
        # Devuelve una lista con la probabilidad y otra con la distancia 
        # correspondiente
        return padd,list(range(distMax+1))
    # Calculamos la longitud de las listas que contienen las dos palabras
    nW = [len(l) for ix,l in enumerate(listas) if (pal1 in l) and (pal2 in l) ]
    # Si solo las contiene una lista no se calcula.
    # Se considera accidental
    if len(nW)<=1:
        return False, False, False, False
    # Se calcula la distribucion dada la longitud de las listas en las 
    # que están presentes
    p,x = getProbAleatoria(nW)
    # Se calcula la probabilidad acumulada para la CDF   
    pacc=[sum(p[0:a]) for a in range(1,len(p)+1)]
    # Se estiman las CDF y la PDF como interpolacion de los datos
    cdf = interp1d(x, pacc, kind='cubic') 
    pdf = interp1d(x, p, kind='cubic') 
    return cdf,pdf,x,nW

def getCdfRandom2(listas,pal1,pal2):
    # Calculamos cual es la distribucion de distancias aleatoria para las 
    # palabras pal1 y pal2 considerando la lista de listas.
    def getProbAleatoria(nW):
        # Calcula la probabilidad de cada una de las distancias para cada 
        # longitud de lista
        # nW es una lista con el número de palabras en cada lista
        #####################################################
        # Calcula el número de informantes
        nInf = len(nW)
        # Calcula la distancia máxima a la que podrán estar dos palabras
        # (primera y ultima de la lista más larga) 
        distMax=max(nW)-1
        # Inicializa el vector de probabilidad
        p=np.zeros((nInf,distMax))
        # Para cada lista (o número de palabras en esa lista)
        for ix,w in enumerate(nW):
            # Para cada distancia posible
            for jx,d in enumerate(range(1,w)):
                # Calculamos la probabilidad Pi,j de que en la lista i, 
                # dos palabras esten a distancia j
                # Dividimos entre el nInformantes para normalizar
                p[ix,jx]=2*(w-d)/(nInf*w*(w-1))
        # La probabilidad de dos palabras de estar a cada distancia 
        # considerando todas las listas es la suma de probabilidades de 
        # cada lista. Añadimos el cero por completar
        padd=[0]+list(np.sum(p,axis=0))
        # Devuelve una lista con la probabilidad y otra con la distancia 
        # correspondiente
        return padd,list(range(distMax+1))
    # Calculamos la longitud de las listas
    nW = [len(l) for ix,l in enumerate(listas)]
    # Calculamos la probabilidad de coocurrencia de las palabras:
    f1 = sum([1 for l in listas if pal1 in l])/len(listas)
    f2 = sum([1 for l in listas if pal2 in l])/len(listas)
    # Se calcula la distribucion dada la longitud de las listas en las 
    # que están presentes
    p,x = getProbAleatoria(nW)
    # Se calcula la probabilidad acumulada para la CDF 
    p = np.asarray(p)*f1*f2
    p[-1]=1-np.sum(p[0:-1])
    pacc=[sum(p[0:a]) for a in range(1,len(p)+1)]
    # Se estiman las CDF y la PDF como interpolacion de los datos
    cdf = interp1d(x, pacc, kind='cubic') 
    pdf = interp1d(x, p, kind='cubic') 
    return cdf,pdf,x,nW

def calcularMatDist(lista_palabras,listas):
    # Calculamos el vector de distancias entre cada par de palabras
    #como una matriz 3dimensional
    listaNumeros = np.asarray(lista_palabras)
    nTypes = len(listaNumeros)
    nInf = len(listas)

    # Encontrar la longitud máxima de las sublistas
    longitud_maxima = max(len(sublista) for sublista in listas)

    # Rellenar las sublistas más cortas con None
    lista_padded = [sublista + [None] * (longitud_maxima - len(sublista)) for sublista in listas]

    # Convertir a un array de numpy
    numeros =  np.array(lista_padded, dtype=object)
    
    matDist=np.zeros((nTypes,nTypes,nInf),dtype=int) 
    for inf in range(nInf):
        row = numeros[inf,:]
        #nPal = sum(row>=0)
        nPal = sum([1 for w in row if w is not None])
        resto = row[0:nPal]
        resto_ix=np.asarray([np.where(listaNumeros==i)[0][0] for i in resto if i in listaNumeros])
        resto_ix2=np.asarray([np.where(resto==i)[0][0] for i in resto if i in listaNumeros])
        for pal in range(nPal):
            centro=row[pal]
            if centro in listaNumeros:
                centro_ix = np.where(listaNumeros==centro)[0][0]# Posicion de la palabra en la matriz
                distancias = np.asarray(list(range(-pal,0))+list(range(nPal-pal))).astype(int) # Distancias de cada palabra al centro
                matDist[centro_ix,resto_ix,inf]=distancias[resto_ix2]
    return matDist

def lista_palabras_unicas(listas):
    lista_palabras = list()
    for l in listas:
        for p in l:
            if p not in lista_palabras:
                lista_palabras.append(p)
    return lista_palabras
             
def get_cdf_real(dist,listas,nW):
    # Obtener la distribución de las tiradas (frecuencia de cada cara)
    distribucion = np.bincount(dist, minlength=max(nW))
    # Normalizar para obtener la distribución en probabilidades
    distribucion_normalizada = distribucion / len(nW)
    # Calcular la CDF empírica
    cdf_empirica = np.cumsum(distribucion_normalizada)
    return cdf_empirica

def get_cdf_real2(dist,listas,nW):
    # Obtener la distribución de las tiradas (frecuencia de cada cara)
    distribucion = np.bincount(dist, minlength=max(nW))
    # Acumulamos las no coincidencias con la máxima distancia
    distribucion[-1]=len(nW)-np.sum(distribucion[0:-1])
    # Normalizar para obtener la distribución en probabilidades
    distribucion_normalizada = distribucion / len(nW)
    # Calcular la CDF empírica
    cdf_empirica = np.cumsum(distribucion_normalizada)
    return cdf_empirica

def generar_matriz_pvalues(lista_palabras,matDist1,listas,min_coocurrencia=4,n_tiradas=100,limite=5):
    # Inicializamos la matriz de p-values
    mat_pval=np.zeros((len(lista_palabras),len(lista_palabras)))
    for ix,w1 in enumerate(lista_palabras):
        fila = lista_palabras.index(w1)
        for jx,w2 in enumerate(lista_palabras[ix+1:]):
            columna = lista_palabras.index(w2)
            # Calculamos el vector de distancias entre las dos palabras
            dist = np.array([int(abs(a1)) for a1 in matDist1[fila,columna,:] if a1!=0])
            if len(dist) >= min_coocurrencia:
                print(str(ix)+" - Análisis de "+w1+" y "+w2+".")
                # Calculamos la PDF y CDF teóricas
                random_CDF,random_PDF,x,nW = getCdfRandom(listas,w1,w2)
                # Calculamos la CDF real de la distribucion de distancias entre las palabras
                CDF_empirica = get_cdf_real(dist,listas,nW)
                # Calculamos la distribución de parámetro D
                D = distribucion_D(random_CDF,random_PDF,x,nW,n_tiradas = n_tiradas)
                max_dist = min(len(CDF_empirica),limite)
                dif_emp=CDF_empirica[0:max_dist]-random_CDF(x)[0:max_dist]
                D_emp = max(dif_emp)
                D_ordenado=sorted(D[:,0])
                p_val=np.searchsorted(D_ordenado,D_emp)/n_tiradas
                mat_pval[fila,columna]=p_val
                mat_pval[columna,fila]=p_val
                print(p_val)
    return mat_pval
                
def distribucion_D(random_CDF,random_PDF,x,nW,n_tiradas,limite=10):
    # Calculamos la distribución de parámetro D
    
    D=np.zeros((n_tiradas,1))
    cdf_list=list()
    P=random_PDF(x)
    random_CDF = random_CDF(x)
    n=len(nW)
    for i in range(n_tiradas):
        tiradas = np.random.choice(len(P), size=n, p=P)    
        # Obtener la distribución de las tiradas (frecuencia de cada cara)
        distribucion = np.bincount(tiradas, minlength=len(P))
        # Normalizar para obtener la distribución en probabilidades
        distribucion_normalizada = distribucion / n
        # Calcular la CDF empírica
        cdf_empirica = np.cumsum(distribucion_normalizada)
        D[i,0]=max(cdf_empirica[0:limite]-random_CDF[0:limite])
    return D

def distribucion_D2(random_CDF,random_PDF,x,nW,n_tiradas,limite):
    # Calculamos la distribución de parámetro D
    
    D=np.zeros((n_tiradas,1))
    cdf_list=list()
    P=random_PDF(x)
    random_CDF = random_CDF(x)
    n=len(nW)
    for i in range(n_tiradas):
        tiradas = np.random.choice(len(P), size=n, p=P)    
        # Obtener la distribución de las tiradas (frecuencia de cada cara)
        distribucion = np.bincount(tiradas, minlength=len(P))
        # Normalizar para obtener la distribución en probabilidades
        distribucion_normalizada = distribucion / n
        # Calcular la CDF empírica
        cdf_empirica = np.cumsum(distribucion_normalizada)
        D[i,0]=max(cdf_empirica[0:limite]-random_CDF[0:limite])
    return D

def visualizar_relacion_nodos(w1,w2,listas,lista_palabras,n_tiradas,vis=True):
    # calculamos la matriz de distancias entre palabras
    matriz_distancias = calcularMatDist(lista_palabras,listas)
    fila = lista_palabras.index(w1)
    columna = lista_palabras.index(w2)
    dist = np.array([int(abs(a1)) for a1 in matriz_distancias[fila,columna,:] if a1!=0])
    random_CDF,random_PDF,x,nW = getCdfRandom(listas,w1,w2)
    CDF_empirica = get_cdf_real(dist,listas,nW)
    D = distribucion_D(random_CDF,random_PDF,x,nW,n_tiradas = n_tiradas)
    D_ordenado=sorted(D[:,0])
    pct_ref = [0.9,0.95,0.975,0.99,0.999]
    D_values=list()
    for p in pct_ref:
        D_values.append(D_ordenado[min(n_tiradas-1,int(np.round(p*n_tiradas)))])
    if vis:
        plt.ion()
        #plt.figure()
        fig, ax = plt.subplots()
        ax.plot(x,CDF_empirica)
        ax.plot(x,random_CDF(x))
        for d in D_values:
            ax.plot(x,[min(1,d+r) for r in random_CDF(x)],linestyle="--",alpha = 0.5)
        ax.set_title('Relación entre '+w1+' y ' +w2+'.', fontsize=16)  # Título principal
        ax.set_ylabel('Porcentaje de coocurrencias', fontsize=14)  # Título del eje X
        ax.set_xlabel('Distancia entre palabras', fontsize=14)  # Título del eje X
        plt.show()
    link = sum([CDF_e>D_values[2]+random_CDF(ix) for ix,CDF_e in enumerate(CDF_empirica)])>0
    no_link = CDF_empirica[1]<random_CDF(1)
    confilict = list()
    if link & no_link:
        print(w1,w2)
        return (w1,w2)
    return 

def visualizar_relacion_nodos2(w1,w2,listas,lista_palabras,n_tiradas,vis=True):
    # calculamos la matriz de distancias entre palabras
    matriz_distancias = calcularMatDist(lista_palabras,listas)
    fila = lista_palabras.index(w1)
    columna = lista_palabras.index(w2)
    dist = np.array([int(abs(a1)) for a1 in matriz_distancias[fila,columna,:] if a1!=0])
    random_CDF,random_PDF,x,nW = getCdfRandom2(listas,w1,w2)
    CDF_empirica = get_cdf_real2(dist,listas,nW)
    D = distribucion_D2(random_CDF,random_PDF,x,nW,n_tiradas = n_tiradas,limite = 10)
    D_ordenado=sorted(D[:,0])
    pct_ref = [0.9,0.95,0.975,0.99,0.999]
    D_values=list()
    for p in pct_ref:
        D_values.append(D_ordenado[min(n_tiradas-1,int(np.round(p*n_tiradas)))])
    if vis:
        plt.ion()
        plt.figure()
        plt.plot(x,CDF_empirica)
        plt.plot(x,random_CDF(x))
        for d in D_values:
            plt.plot(x,[min(1,d+r) for r in random_CDF(x)],linestyle="--",alpha = 0.5)
        plt.show()
    link = sum([CDF_e>D_values[2]+random_CDF(ix) for ix,CDF_e in enumerate(CDF_empirica)])>0
    no_link = CDF_empirica[1]<random_CDF(1)
    confilict = list()
    if link & no_link:
        print(w1,w2)
        return (w1,w2)
    return 

def realizar_ensayo(filter_data,salto_data):
    # Asignamos un código al ensayo
    asignar_codigo(filter_data,salto_data=salto_data)
    lista_palabras = filter_data['lista_palabras']
    listas = filter_data['listas']
    # Creamos la matriz base:
    m = filter_data['matriz_pvalues']
    th = filter_data['umbral_pvalue']
    matriz_base = generar_matriz_adyacencia(m,umbral_pvalue=th )
    # Calculamos la matriz de pesos según la opción
    tipo = filter_data['tipo_pesos']
    if tipo == 'weighted':
        mat_pesos = matriz_base
    elif tipo == 'binary':
        mat_pesos = matriz_base
        mat_pesos[np.where(matriz_base>0)]=1
    elif tipo == 'optim':
        mat_pesos = matriz_base
        mat_pesos[np.where(matriz_base>0)]=1
    elif tipo == 'communities':
        mat_pesos = matriz_base
        mat_pesos[np.where(matriz_base>0)]=1
        G = generar_grafo(lista_palabras,mat_pesos)
        G = limpiar_grafo(G)
        G, comms, colors = calcular_comunidades(G)
        for c in comms:
            for p1 in c:
                for p2 in c:
                    if p1!=p2:
                        ix = lista_palabras.index(p1)
                        jx = lista_palabras.index(p2)
                        mat_pesos[ix,jx]=1
    elif tipo == 'externo':
        mat_pesos = filter_data['matriz_externa']
    # Calculamos la columna de probabilidades de salto desde cada estado
    tipo = salto_data['tipo_salto']
    if tipo == 'uniform':
        p_salto = salto_data['probabilidad_salto'] * np.ones(len(lista_palabras))
    elif tipo == 'ajustada':
        G = generar_grafo(lista_palabras,mat_pesos)
        G = limpiar_grafo(G)
        A,B = ajustar_probabilidad_salto(listas,G)
        p_salto = np.zeros(len(lista_palabras))
        for ix,pal in enumerate(lista_palabras):
            if pal in G.nodes:
                n_v = len(list(G.neighbors(pal)))
                p_salto[ix]=1-A*n_v/(B+n_v)
            else:
                p_salto[ix]=1
    elif tipo == 'especifica':
        a=1
    # Calculamos la fila de probabilidades de destino hacia cada estado
    tipo = salto_data['destino_salto']
    if tipo == 'uniform':
        destino_salto = np.ones(len(lista_palabras))
    elif tipo == 'disponibilidad':
        # Calculamos la disponibilidad
        destino_salto = calcular_disponibilidad(listas,lista_palabras)
        
    elif tipo == 'especifica':
        a=1
    elif tipo == 'frecuencia':
        a=1
    #G = generar_grafo(lista_palabras,mat_pesos)
    #G = limpiar_grafo(G)
    #G, comms, colors = calcular_comunidades(G)
    #big_comms = [c for ix,c in enumerate(comms) if len(c)>5]


    #p_salto,destino_salto = construir_matriz_saltos_locales(p_salto,destino_salto,big_comms,lista_palabras)
    
    matriz_transicion = construir_matriz_transicion(p_salto,destino_salto,mat_pesos)
    sub_mats = (p_salto,destino_salto,mat_pesos)
    tipo = filter_data['tipo_pesos']
    if (tipo == 'optim') | (tipo == 'communities'):
        for _ in range(3):
            sub_mats = optimizar_modelo(listas,lista_palabras,sub_mats,matriz_transicion)
            matriz_transicion = construir_matriz_transicion(sub_mats[0],sub_mats[1],sub_mats[2])
    return matriz_transicion,(sub_mats[0],sub_mats[1],sub_mats[2])

def construir_matriz_transicion(p_salto,destino_salto,mat_pesos):
    # Comprobamos la cantidad de saltos
    aux = p_salto.shape
    if len(aux)==1:
        A= np.zeros((1,1))
        B = (destino_salto/np.sum(destino_salto)).reshape(1,len(destino_salto))
        C = p_salto.reshape(len(p_salto),1)
        D = np.zeros((len(destino_salto),len(p_salto)))
        norm_col = p_salto
    else:
        n = aux[1]
        A = np.zeros((n,n))
        B = destino_salto
        C = p_salto
        D = np.zeros((aux[0],aux[0]))
        norm_col = np.sum(p_salto,axis=1)

    for ix,fila in enumerate(mat_pesos):
        if np.sum(fila)==0:
            if norm_col[ix] > 0:
                C[ix,0] = 1
        elif norm_col[ix] >= 0:
            D[ix,:]=fila / fila.sum() * (1-norm_col[ix])
      
            
            
    # Montar la matriz
    bottom = np.hstack((C,D))
    top = np.hstack((A,B))
    matriz_transicion = np.vstack((top,bottom))
    return matriz_transicion

def eliminar_estado_salto(matriz_transicion):
    sub_matriz = matriz_transicion[1:,1:]
    matriz = np.outer(matriz_transicion[1:,0], matriz_transicion[0,1:])
    return sub_matriz+matriz
    
def asignar_codigo(filter_data,salto_data=None):
    lista_codigos = list()
    lista_codigos.append(str(filter_data['umbral_pvalue']))
    lista_codigos.append(str(filter_data['tipo_pesos'][0:3]))
    if salto_data is not None:
        lista_codigos.append(str(salto_data['tipo_salto'][0:3]))
        lista_codigos.append(str(salto_data['destino_salto'][0:3]))
    return "-".join(lista_codigos).replace(".","_")
    
def evaluar_LL(lista_palabras,listas,mat_trans,communities=None):
    lista_probs = list()
    for lista in listas:
        lista_probs.append(-np.log(calcular_verosimilitud_lista(lista_palabras,lista,mat_trans)))
    if communities is not None:
        palabras_comunidades = list()
        for c in communities:
            palabras_comunidades = list(c)+palabras_comunidades
        coste=0
        for probs,palabras in zip(lista_probs,listas):
            coste=coste+sum([prob for prob,pal in zip(probs,palabras) if pal in palabras_comunidades])
        return coste,lista_probs
    return sum([sum(l) for l in lista_probs]),lista_probs

def explorar_variacion(candidatos,variacion,sub_mats,lista_palabras,listas,sub_listas,ref_list,comms):
    temp = list()
    for i_edge, edge in enumerate(candidatos):
        print('Analizando la arista '+ str(i_edge) + ' de ' + str(len(candidatos)))
        mat = sub_mats[2].copy()
        p1 = edge[0]
        p2 = edge[1]
        print(p1+p2)
        fila = lista_palabras.index(p1)
        columna = lista_palabras.index(p2)
        nuevo_valor = np.max([0,sub_mats[2][fila,columna] +variacion])
        mat[fila,columna] = nuevo_valor
        mat[columna,fila] = nuevo_valor
        mat_trans_temp = construir_matriz_transicion(sub_mats[0],sub_mats[1],mat)
        mejora_list = list()
        for l in sub_listas:
            aux_listas = [listas[a] for a in l]
            aux,_ = evaluar_LL(lista_palabras,aux_listas,mat_trans_temp,communities=comms)
            mejora_list.append(aux)
        resultado = all(a < b for a, b in zip(mejora_list, ref_list))
        print(ref_list)
        print(mejora_list)
        if resultado:
            print('Se añade la arista ' + str(edge) +' a la lista.')
            temp.append(edge)
    return temp

def optimizar_modelo(listas,lista_palabras,sub_mats,mat_trans):
    G = generar_grafo(lista_palabras,sub_mats[2])
    G = limpiar_grafo(G)
    G, comms, colors = calcular_comunidades(G)
    # Elegimos la separacion de las listas al azar:
    n_sublistas = 4
    sub_listas=list()
    n_listas = len(listas)
    indices = list(range(n_listas))
    random.shuffle(indices)
    tam_sub_lista = int(round(n_listas/n_sublistas))
    for i in range(n_sublistas-1):
        sub_listas.append(indices[i*tam_sub_lista:(i+1)*tam_sub_lista])
    sub_listas.append(indices[(n_sublistas-1)*tam_sub_lista:])
    #################################################
    # Calculamos el valor de referencia inicial
    ref_list = list()
    for l in sub_listas:
        aux_listas = [listas[a] for a in l]
        aux,_ = evaluar_LL(lista_palabras,aux_listas,mat_trans,comms)
        ref_list.append(aux)
    ############################################
    # Inicializamos la optimización
    
    subidas = list(G.edges())
    bajadas = list(G.edges())
    cont = True
    primera = True
    ##############################################
    # Comienza el algoritmo
    while cont:
        print("La lista de subidas contiene:")
        print(len(subidas))
        print("La lista de bajadas contiene:")
        print(len(bajadas))
        
        subidas_temp = explorar_variacion(subidas,1,sub_mats,lista_palabras,listas,sub_listas,ref_list,comms)
        if primera:
            primera = False
            for edge in subidas_temp:
                bajadas.remove(edge)
        bajadas_temp = explorar_variacion(bajadas,-1,sub_mats,lista_palabras,listas,sub_listas,ref_list,comms)
        mat_mejorada = incluir_mejoras_mat_pesos(subidas_temp,bajadas_temp,lista_palabras,sub_mats[2])
        new_ref_list = list()
        for l in sub_listas:
            aux_listas = [listas[a] for a in l]
            mat_mejorada_trans = construir_matriz_transicion(sub_mats[0],sub_mats[1],mat_mejorada)
            aux,_ = evaluar_LL(lista_palabras,aux_listas,mat_mejorada_trans,comms)
            new_ref_list.append(aux)
        resultado = all(a + 5 < b for a, b in zip(new_ref_list, ref_list))
        if resultado:
            print(ref_list)
            print(new_ref_list)
            ref_list = new_ref_list
            subidas = subidas_temp
            bajadas = bajadas_temp
            sub_mats = (sub_mats[0],sub_mats[1],mat_mejorada)
        else:
            print("Abortamos la mejora")
            cont = False
    return sub_mats
            
def contar_rachas(lista_de_listas):
    rachas = defaultdict(int)
    
    for lista in lista_de_listas:
        contador = 0
        
        for elemento in lista:
            if elemento == 1:
                contador += 1
            else:
                if contador > 0:
                    rachas[contador] += 1
                contador = 0
        
        if contador > 0:
            rachas[contador] += 1

    return dict(rachas)    

def normalizar_matriz(matriz):
    matriz = np.array(matriz, dtype=float)  # Asegúrate de que sea float para evitar problemas de división
    sumas_filas = matriz.sum(axis=1, keepdims=True)  # Suma de cada fila con formato de columna
    matriz_normalizada = np.zeros(matriz.shape)
    for ix in range(matriz.shape[0]):
        if sumas_filas[ix]>0:
            matriz_normalizada[ix,:]=matriz[ix,:]/sumas_filas[ix]
    return matriz_normalizada

def construir_matriz_saltos_locales(p_salto_inicio,destino_inicio,big_comms,lista_palabras):
    p_salto_comm = np.zeros((len(lista_palabras),1+len(big_comms)))
    p_salto_comm[:,0] = p_salto_inicio.copy()
    coef = 0.15 * np.ones(len(big_comms))
    for c in range(len(big_comms)):
        for p,v in zip(lista_palabras,p_salto_inicio):
            if p in big_comms[c]:
                ix = lista_palabras.index(p)

                p_salto_comm[ix,1+c] = coef[c] * p_salto_inicio[ix]
                p_salto_comm[ix,0] = (1-coef[c]) * p_salto_inicio[ix]
    destino_comm = np.zeros((1+len(big_comms),len(lista_palabras)))
    destino_comm[0,:] = destino_inicio.copy()
    for c in range(len(big_comms)):
        for p,v in zip(lista_palabras,destino_inicio):
            if p in big_comms[c]:
                ix = lista_palabras.index(p)
                destino_comm[1+c,ix] = destino_inicio[ix]
                #destino_comm[0,ix] = 0
    destino_comm = normalizar_matriz(destino_comm)
    return p_salto_comm,destino_comm

def expandir_matriz_transicion(listas_new,lista_palabras,mat_trans):
    
    lista_palabras_new = lista_palabras_unicas(listas_new)
    lista_palabras_ausentes = [p for p in lista_palabras_new if p not in lista_palabras]
    n_ausentes = len(lista_palabras_ausentes)
    n_presentes = len(lista_palabras)
    A = np.ones((n_ausentes,1))
    B = np.zeros((n_ausentes,n_presentes))
    C = np.zeros((n_ausentes,n_ausentes))
    D = np.zeros((n_presentes,n_ausentes))
    E = min(mat_trans[0,1:])*np.ones((1,n_ausentes))
    lista_palabras_exp = lista_palabras+lista_palabras_ausentes

    mat_trans_exp = np.hstack((np.vstack((mat_trans,np.hstack((A,B)))),np.vstack((E,D,C))))
    mat_trans_exp[0,:]=mat_trans_exp[0,:]/np.sum(mat_trans_exp[0,:])
    return mat_trans_exp,lista_palabras_exp

def calcular_distribucion_estacionaria(matriz,k=6):
    # Convertirla en ergódica:
    if es_matriz_ergodica(matriz):
        m_ergo = matriz
    else:
        print('La matriz no es ergódica. Se ajusta para que lo sea.')
        m_ergo = matriz+np.min(matriz[np.where(matriz>0)])*(10**-k)*(np.ones(matriz.shape)-np.identity(matriz.shape[0]))
    # Convertirla en matriz de transicion:
    m_norm = normalizar_matriz(m_ergo)
    # Calcular autovalores y autovectores
    from scipy.linalg import eig
    values, vectors = eig(m_norm.T)
    # Obtener el autovector asociado al autovalor 1
    stationary_vector = np.real(vectors[:, np.isclose(values, 1)])
    stationary_distribution = stationary_vector / stationary_vector.sum()
    stationary_distribution = stationary_distribution.flatten()
    if (len(stationary_distribution)!=matriz.shape[0]) & (k>2):
        print("Error en la ergodicidad de la matriz.")
        stationary_distribution = calcular_distribucion_estacionaria(matriz,k=k-1)
    return stationary_distribution

def calcular_rmse_edges(G,lista_palabras,lista_palabras_sintetica,mat_dist,mat_dist_sintetica):
    mat_r = np.zeros((G.number_of_edges(),5))
    mat_r_s = np.zeros((G.number_of_edges(),5))
    for ix,edge in enumerate(G.edges):
        w1 = edge[0]
        w2 = edge[1]
        ix1 =lista_palabras.index(w1)
        ix2 =lista_palabras.index(w2)
        distancias = mat_dist[ix1,ix2,:]
        if (w1 in lista_palabras_sintetica) & (w2 in lista_palabras_sintetica):
            ix1 =lista_palabras_sintetica.index(w1)
            ix2 =lista_palabras_sintetica.index(w2)
            distancias_s = mat_dist_sintetica[ix1,ix2,:]
        else:
            distancias_s = np.zeros(3)
        for i in range(5):
            mat_r[ix,i]=sum(abs(distancias)==i+1)
            mat_r_s[ix,i]=sum(abs(distancias_s)==i+1)
    return np.sqrt(np.mean((mat_r-mat_r_s)**2,axis=0))

def calcular_rmse_bigrams(lista_palabras,lista_palabras_sintetica,mat_dist,mat_dist_sintetica):
    lista_palabras_union = list(set(lista_palabras+lista_palabras_sintetica))
    bi_mat = np.zeros((len(lista_palabras_union),len(lista_palabras_union)))
    bi_mat_sintetica = np.zeros((len(lista_palabras_union),len(lista_palabras_union)))
    for fila,w1 in enumerate(lista_palabras_union):
        for columna,w2 in enumerate(lista_palabras_union):
            if (w1 in lista_palabras) & (w2 in lista_palabras):
                ix1 = lista_palabras.index(w1)
                ix2 = lista_palabras.index(w2)
                distancias = mat_dist[ix1,ix2,:]
                bi_mat[fila,columna]=sum(abs(distancias)==1)
            if (w1 in lista_palabras_sintetica) & (w2 in lista_palabras_sintetica):
                ix1 = lista_palabras_sintetica.index(w1)
                ix2 = lista_palabras_sintetica.index(w2)
                distancias = mat_dist_sintetica[ix1,ix2,:]
                bi_mat_sintetica[fila,columna]=sum(abs(distancias)==1)
    error = list()
    edge = list()
    orig = list()
    sint=list()           
    for ix1,w1 in enumerate(lista_palabras_union):
        for ix2,w2 in enumerate(lista_palabras_union):
            if bi_mat[ix1,ix2]+bi_mat_sintetica[ix1,ix2]>0:
                error.append(bi_mat[ix1,ix2]-bi_mat_sintetica[ix1,ix2])
                edge.append((w1,w2))
                orig.append(bi_mat[ix1,ix2])
                sint.append(bi_mat_sintetica[ix1,ix2])
                
    e=np.array(error)
    return {'rmse':np.sqrt(np.mean((e)**2)),
            'edges':edge,
            'original':np.array(orig),
            'sintetica':np.array(sint)}

def calcular_GTOM(matriz_pesos,lista_palabras,vecindad=2):
    # Convertimos la matriz en binaria
    matriz_pesos[np.where(matriz_pesos>0)]=1
    
    # Identificamos los nodos con enlaces
    validos = np.where(np.sum(matriz_pesos,axis=1)>0)[0]
    # Podamos la matriz y la lista de palabras:
    matriz_pesos = matriz_pesos[validos,:][:,validos]
    lista_palabras_G = [p for ix,p in enumerate(lista_palabras) if ix in validos]

    T = gtom(sprs.csc_matrix(matriz_pesos),vecindad).todense()
    return T,lista_palabras_G

def clusterizar_T(gtom_matrix, n_clusters,labels,no_plot=False):
    # Crear el linkage
    distance_matrix = 1 - gtom_matrix
    condensed_distance = squareform(distance_matrix)
    Z = linkage(condensed_distance, method='average')  # Usamos 1 - similitud para crear distancias
    Z = linkage(1 - gtom_matrix, method='average')  # Usamos 1 - similitud para crear distancias
    # Dendrograma opcional para visualizar
    if not no_plot:
        plt.figure()
    dendro = dendrogram(Z, labels=labels, no_plot=False,leaf_font_size = 14)
    if not no_plot:
        plt.show()
    # Formar clusters
    labels = fcluster(Z, t=n_clusters, criterion='maxclust')
    return labels, dendro['leaves']

def optimizar_clusters(gtom_matrix,lista_palabras,max_bouldin=20):
    # Mostramos el dendrograma
    distance_matrix = 1 - gtom_matrix
    condensed_distance = squareform(distance_matrix)
    Z = linkage(condensed_distance, method='average')
    Z = linkage(1 - gtom_matrix, method='average')  # Usamos 1 - similitud para crear distancias
    plt.figure()
    dendro = dendrogram(Z, labels=lista_palabras, no_plot=False)
    # Calculamos el indice davies bouldin
    davies_bouldin_scores = []
    for k in range(2, max_bouldin + 1):  # De 2 hasta max_clusters
        n_clusters = k
        labels,leaves = clusterizar_T(gtom_matrix, n_clusters,lista_palabras,no_plot=True)
        # Calcular el índice Davies-Bouldin
        db_score = davies_bouldin_score(np.asarray(gtom_matrix), labels)
        davies_bouldin_scores.append(db_score)
    plt.figure()
    plt.plot(davies_bouldin_scores)
    plt.show()
    return

def asignar_colores(labels):
    comms = list()
    for i in range(1,1+max(labels)):
        comms.append([ix for ix,l in enumerate(labels) if l ==i])
        
    # Crear un diccionario para asignar colores a las comunidades
    color_map = {}
    colores_suaves = [
        "#E6E6FA",  # Lavanda
        "#ADD8E6",  # Celeste
        "#FFB6C1",  # Rosa claro
        "#98FF98",  # Menta
        "#FFFFE0",  # Amarillo pálido
        "#FFDAB9",  # Melocotón
        "#DDA0DD",  # Lila
        "#90EE90",  # Verde claro
        "#87CEEB",  # Azul cielo
        "#F08080",  # Coral claro
        "#F5F5DC",  # Beige
        "#AFEEEE",  # Turquesa claro
        "#E0B0FF",  # Lavanda pálido
        "#FFD1DC",  # Rosa pálido
        "#F5FFFA"   # Verde menta
    ]
    colors = itertools.cycle(colores_suaves)  # Puedes añadir más colores si es necesario
    for community, color in zip(comms, colors):
        for node in community:
            color_map[node] = color
    # Obtener los colores de los nodos
    node_colors = [color_map[node] for node in range(len(labels))]
    return comms,node_colors

from matplotlib.patches import Rectangle

def plot_heatmap_with_clusters(matrix, cluster_labels,lista_palabras, title="GTOM Heatmap con Clústeres"):
    """
    Dibuja un heatmap de una matriz con cuadrados que delimitan los clústeres.
    
    Args:
        matrix (np.ndarray): Matriz GTOM reordenada.
        cluster_labels (list[int]): Etiquetas de los clústeres, reordenadas según el dendrograma.
        title (str): Título del gráfico.
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, cmap='coolwarm', square=True, cbar=True)

    # Calcular posiciones de los límites de los clústeres
    unique_clusters, counts = np.unique(cluster_labels, return_counts=True)
    cluster_limits = np.cumsum(counts)

    # Dibujar cuadrados
    for i, limit in enumerate(cluster_limits):
        if i == 0:
            start = 0
        else:
            start = cluster_limits[i - 1]
        
        # Dibujar un rectángulo alrededor del clúster
        plt.gca().add_patch(Rectangle((start, start), limit - start, limit - start,
                                      fill=False, edgecolor='black', lw=2))
    # Etiquetas del eje y (las mismas etiquetas que los índices de la matriz)
    y_labels = lista_palabras
    plt.yticks(0.5+np.arange(len(matrix)), y_labels, rotation=0)
    
    plt.title(title)
    plt.show()
    
def reorder_matrix(gtom_matrix, cluster_labels):
    # Crear un índice basado en los clústeres
    sorted_indices = np.argsort(cluster_labels)
    
    # Reordenar la matriz
    reordered_matrix = gtom_matrix[sorted_indices, :][:, sorted_indices]
    
    return reordered_matrix, sorted_indices
from scipy.stats import chisquare
def adaptar_nuevas_listas(listas,listas_nuevas):
    palabras = lista_palabras_unicas(listas)
    apar = calcular_aparicion(listas,palabras)
    unicas = [p for p,a in zip(palabras,apar) if a == 1/len(listas)]
    contador = list()
    for l in listas:
        contador.append(sum([1 for p in l if p in unicas]))
    teoricas=list()
    for k in range(max(contador)+1):
        teoricas.append(sum([1 for c in contador if c ==k]))
    listas_adaptadas=list()
    ocurridas=list()
    for l in listas_nuevas:
        lista = list()
        contador_adaptaciones = 0
        for p in l:
            if p not in palabras:
                s = random.sample(unicas,1)[0]
                lista.append(s)
                contador_adaptaciones += 1
            else:
                lista.append(p)
        ocurridas.append(contador_adaptaciones)
        listas_adaptadas.append(lista)
    teoricas_2=list()
    for k in range(max(contador)+1):
        teoricas_2.append(sum([1 for c in ocurridas if c ==k]))
    # Test chi-cuadrado
    #chi2, p_value = chisquare(ocurridas, f_exp=teoricas)
    return listas_adaptadas,np.asarray(teoricas)/sum(teoricas),np.asarray(teoricas_2)/sum(teoricas_2)
"""
def calcular_graph_cn(listas,lista_palabras,w,f,c):
    from scipy.stats import beta
    def flatten_list(l, numtimes=1):
        l1 = [item for sublist in l if isinstance(sublist,list) or isinstance(sublist,np.ndarray) for item in sublist]
        l = l1+[item for item in l if not isinstance(item,list) and not isinstance(item,np.ndarray)]
        if numtimes > 1:
            l = flatten_list(l, numtimes-1)
        return l
    def pci_lowerbound(cooccur, total, alpha):
        alpha_2 = alpha * 0.5
        return beta.ppf(alpha_2, cooccur, total - cooccur + 1)
    
    Xs = list()
    for l in listas:
        x =list()
        for p in l:
            x.append(lista_palabras.index(p))
        Xs.append(x)
    
    numnodes = len(lista_palabras)
    graph=np.zeros((numnodes, numnodes)).astype(int)         # empty graph

    # frequency of co-occurrences within window (w)
    for x in Xs:                                             # for each list
        cooccur_within_list = []                             # only count one cooccurence per list (for binomial test)
        for pos in range(len(x)):                            # for each item in list
            for i in range(1, w+1):                          # for each window size
                if pos+i<len(x):
                    if (x[pos], x[pos+i]) not in cooccur_within_list:
                        graph[x[pos],x[pos+i]] += 1
                        graph[x[pos+i],x[pos]] += 1
                        cooccur_within_list.append((x[pos], x[pos+i]))
                        cooccur_within_list.append((x[pos+i], x[pos]))

    # exclude edges with co-occurrences less than frequency (f) and binarize
    # but first save co-occurence frequencies
    cooccur = np.copy(graph)
    for i in range(len(graph)):
        for j in range(len(graph)):
            if graph[i, j] < f:
                graph[i, j] = 0
            else:
                graph[i, j] = 1
    limits = np.zeros(graph.shape)
    p_l = np.zeros(graph.shape)              
    # check if co-occurrences are due to chance
    if c<1:
        setXs=[list(set(x)) for x in Xs]                              # unique nodes in each list
        flatX=flatten_list(setXs)                                     # flattened
        xfreq=[flatX.count(i) for i in range(numnodes)]               # number of lists each item appears in (at least once)
        listofedges=list(zip(*np.nonzero(graph)))                           # list of edges in graph to check
        numlists=float(len(Xs))
        meanlistlength=np.mean([len(x) for x in Xs])
    
        # Goni et al. (2011), eq. 10
        p_adj = (2.0/(meanlistlength*(meanlistlength-1))) * ((w*meanlistlength) - ((w*(w+1))/2.0))
        for i,j in listofedges:
            p_linked = (xfreq[i]/numlists) * (xfreq[j]/numlists) * p_adj
            #ci=pci(cooccur[i,j],numlists,alpha=c,method="beta")[0]    # lower bound of Clopper-Pearson binomial CI
            ci = pci_lowerbound(cooccur[i,j], numlists, c)             # lower bound of Clopper-Pearson binomial CI
            limits[i,j]=ci
            limits[j,i]=ci
            p_l[i,j]=p_linked
            p_l[j,i]=p_linked
            
            if (p_linked >= ci):                                        # if co-occurrence could be due to chance, remove edge
                graph[i,j]=0
                graph[j,i]=0

    return graph,cooccur,limits,p_l
"""
def es_matriz_ergodica(P):
    # Crear un DiGraph
    G = nx.DiGraph()

    # Añadir nodos y bordes con pesos
    n = P.shape[0]
    for i in range(n):
        for j in range(n):
            if P[i, j] > 0:  # Añadir solo si hay un peso positivo
                G.add_edge(i, j, weight=P[i, j])
    # Verificar conectividad fuerte
    is_strongly_connected = nx.is_strongly_connected(G)
    print("¿Es fuertemente conexo?", is_strongly_connected)

    # Verificar aperiodicidad
    is_aperiodic = nx.is_aperiodic(G)
    print("¿Es aperiódico?", is_aperiodic)

    # Conclusión
    is_ergodic = is_strongly_connected and is_aperiodic
    print("¿Es ergódico?", is_ergodic) 
    return is_ergodic               

def identificar_outliers(listas):
    lista_palabras = lista_palabras_unicas(listas)
    aparicion = calcular_aparicion(listas,lista_palabras)
    apar_listas=[[aparicion[lista_palabras.index(p)] for p in l] for l in listas]
    a_list=list()
    for a in apar_listas:
        a_list.append(-np.log(np.prod(np.asarray(a))**(1/len(a))))
        
    data = np.asarray(a_list)

    from scipy.stats import lognorm

    shape, loc, scale = lognorm.fit(data, floc=0)  # Ajuste a los datos
    x = np.linspace(min(data), max(data), 100)
    pdf = lognorm.pdf(x, shape, loc, scale)

    plt.hist(data, bins=20, density=True, alpha=0.6, color='gray', label='Datos')
    plt.plot(x, pdf, label=f'Distribución Log-Normal')
    plt.legend()
    plt.show()
    # Log-transformación
    log_data = np.log(data)
    # Calcular media y desviación estándar
    mean = np.mean(log_data)
    std = np.std(log_data)

    # Definir límites para outliers (±3 desviaciones estándar, por ejemplo)
    lower_limit = mean - 3 * std
    upper_limit = mean + 3 * std

    # Detectar outliers
    log_outliers = (log_data < lower_limit) | (log_data > upper_limit)
    outliers_trans = data[log_outliers]
    outliers_trans_idx = np.where(log_data>upper_limit)
    listas_limpias = [l for ix,l in enumerate(listas) if ix not in outliers_trans_idx[0]]
    print("Los informantes "+str(outliers_trans_idx[0]) + " son outliers.")
    return listas_limpias

def optimizar_exponente(exponentes,n,aparicion_referencia,listas,lista_palabras,p_salto,matriz_pesos):
    listas_exp=list()
    lista_palabras_exp=list()
    mat_salto_exp=list()
    for e in exponentes:
        aparicion_input = aparicion_referencia**e
        mat_trans_salto=construir_matriz_transicion(p_salto * np.ones(len(lista_palabras)),aparicion_input,matriz_pesos)
        # Generamos listas sintéticas:
        listas_sinteticas = list()
        for i in range(n):
            for l in listas:
                listas_sinteticas.append(generar_secuencia(mat_trans_salto, len(l),lista_palabras))
        lista_palabras_sintetica = lista_palabras_unicas(listas_sinteticas)
        listas_exp.append(listas_sinteticas)
        lista_palabras_exp.append(lista_palabras_sintetica)
        mat_salto_exp.append(mat_trans_salto)
    return listas_exp,lista_palabras_exp,mat_salto_exp

def optimizar_input_salto(p_salto,listas,lista_palabras,matriz_pesos,aparicion_referencia,aparicion_input=None,ref=0.0003,n=10,max_it=4):
    if aparicion_input is None:
        aparicion_input = aparicion_referencia.copy()
    it=0
    while True:
        mat_trans_salto=construir_matriz_transicion(p_salto * np.ones(len(lista_palabras)),aparicion_input,matriz_pesos)
        # Generamos listas sintéticas:
        listas_sinteticas = list()
        for i in range(n):
            for l in listas:
                listas_sinteticas.append(generar_secuencia(mat_trans_salto, len(l),lista_palabras))
        lista_palabras_sintetica = lista_palabras_unicas(listas_sinteticas)
        # Calculamos indicadores para comparar las listas sintéticas y las originales
        aparicion_sintetica = calcular_aparicion(listas_sinteticas,lista_palabras_sintetica)
        ap_s_o=list()
        for w in lista_palabras:
            if w in lista_palabras_sintetica:
                ap_s_o.append(aparicion_sintetica[lista_palabras_sintetica.index(w)])
            else:
                ap_s_o.append(0.1*min(aparicion_referencia))
        aparicion_sintetica = np.asarray(ap_s_o)/np.sum(np.asarray(ap_s_o))

        posiciones = np.argsort(aparicion_referencia)[::-1]  # Ordenamos de menor a mayor y luego invertimos
        ap_sort = [aparicion_referencia[p] for p in posiciones]
        ap_sint_sort = [aparicion_sintetica[p] for p in posiciones]
        plt.figure()
        plt.plot(ap_sort)
        plt.plot(ap_sint_sort)
        
        #plt.plot(aparicion_sintetica)
        error = abs(aparicion_referencia-aparicion_sintetica)
        rmse = np.sqrt(np.mean((aparicion_referencia-aparicion_sintetica)**2))
        print(rmse)
        if rmse<ref:
            return listas_sinteticas,aparicion_input
        error_bajo = np.where(error<0.0005)
        error_alto = np.where(error>=0.0005)
        aparicion_input[error_bajo] = aparicion_input[error_bajo]*(1+aparicion_referencia[error_bajo])/(1+aparicion_sintetica[error_bajo])
        aparicion_input[error_alto] = aparicion_input[error_alto]*(0+aparicion_referencia[error_alto])/(0+aparicion_sintetica[error_alto])
        it+=1
        if it>max_it:
            return listas_sinteticas,aparicion_input
    return listas_sinteticas,aparicion_input

from scipy.stats import ks_2samp
def analisis_cantidad(listas,view=True):
    # Obtenemos la longitud de las listas
    lon = [len(l) for l in listas]
    data = np.asarray(lon)
    # Calculamos la media y la desviacion tipica
    mu = np.mean(data)
    sigma = np.std(data)
    # Definimos el dominio del eje x
    x=np.arange(0,max(data))
    # Calculamos las probabilidades dela normal discretizada
    probs = norm.cdf(x + 0.5, mu, sigma) - norm.cdf(x - 0.5, mu, sigma)
    probs /= probs.sum()  # Normalizar para asegurar que sumen 1
    # Generar muestras discretas
    discrete_samples = np.random.choice(x, size=539*10, p=probs)
    result = ks_2samp(discrete_samples, data)
    if view == True:
        plt.hist(data, bins=np.arange(-0.5, max(data)+1.5, 1), density=True, alpha=0.6, color='gray', edgecolor='black', label='Datos')
        plt.plot(x, probs, label=f'Distribución Normal Discretizada($\mu={mu:.2f}, \sigma={sigma:.2f}$)')
        plt.legend()
        plt.show()
    print(f"P-valor test KS: {result[1]:.4f}")
    if result[1] > 0.05:
        print("No se puede rechazar la hipótesis nula: los datos pueden representarse por la normal discretizada.")
    else:
        print("Se rechaza la hipótesis nula: los datos no se ajustan bien a una distribución normal discretizada.")
    return mu,sigma

from scipy.stats import kstest
from scipy.stats import linregress
def analisis_aparicion(listas,slope = None,mean_lon = None,dist_train=(None,None)):
    sintetica = True
    if slope is None:
        sintetica = False
    lista_palabras = lista_palabras_unicas(listas)
    aparicion = calcular_aparicion(listas,lista_palabras)
    # Calculamos la probabilidad de cada palabra de estar en la lista y
    # obtenemos la media geométrica de cada lista
    apar_lista=list()
    lon=list()
    for l in listas:
        lon.append(len(l))
        a_list=list()
        for p in l:
            ix = lista_palabras.index(p)
            a_list.append(aparicion[ix])
        apar_lista.append(np.prod(np.asarray(a_list))**(1/len(a_list)))
    if mean_lon is None:
        x = np.asarray(lon)-np.mean(lon)
    else:
        x = np.asarray(lon)-mean_lon
    
    y=np.asarray(apar_lista)
    if slope is None:
        # Ajuste lineal
        slope, intercept, r_value, p_value, std_err = linregress(x, y)
    y_hat = y - x * slope
    # Preparamos los datos para el ajusta y la visualizacion
    data = y_hat
    mu = np.mean(data)
    sigma = np.std(data)
    x = np.linspace(0, max(data), 100)
        
    pdf = norm.pdf(x, mu, sigma)
    # Trazar el histograma y la curva
    #plt.hist(data, bins=20, density=True, alpha=0.6, color='gray', label='Datos')
    plt.figure()
    plt.hist(data, bins=np.arange(-0.05/2, 1.05, 0.05), density=True, alpha=0.6, color='gray', edgecolor='black', label='Datos')

    plt.plot(x, pdf, label=f'Distribución Normal ($\mu={mu:.2f}, \sigma={sigma:.2f}$)')
    if sintetica:
        x = np.linspace(0, dist_train[0]*2, 100)
        pdf_t = norm.pdf(x, dist_train[0], dist_train[1])
        plt.title("Distribución de la verosimilitud media por palabra en las listas sintéticas")
        plt.plot(x, pdf_t, label=f'Distribución Normal entrenamiento ($\mu={dist_train[0]:.2f}, \sigma={dist_train[1]:.2f}$)')
    else:
        plt.title("Distribución de la verosimilitud media por palabra en las listas de entrenamiento")
    plt.legend()
    plt.show()

    # Realizar el test KS con la normal ajustada
    result = kstest(data, lambda x: norm.cdf(x, loc=mu, scale=sigma))

    print(f"P-valor test KS: {result.pvalue:.4f}")
    if result.pvalue > 0.05:
        print("No se puede rechazar la hipótesis nula: los datos pueden representarse por la normal.")
    else:
        print("Se rechaza la hipótesis nula: los datos no se ajustan bien a una distribución normal.")
    return mu,sigma,np.mean(lon),slope

def analisis_coocurrencia(listas,n_set,th,slope=None,mean_lon=None,dist_train=(None,None)):
    sintetica = True
    if slope is None:
        sintetica = False
    # Cargamos la matriz de p_values
    n_tiradas=10000
    min_coocurrencia = 4
    limite=10
    nombre_fichero = 'p_values_set_'+str(n_set)+'_'+str(n_tiradas)+'-'+str(min_coocurrencia)+'-'+str(limite)+'.txt'
    nombre_fichero_pal = 'palabras_set_'+str(n_set)+'_'+str(n_tiradas)+'-'+str(min_coocurrencia)+'-'+str(limite)+'.txt'
    matriz_pvalues,lista_palabras = cargar_matriz_pvalues(nombre_fichero_p = nombre_fichero,
                                                            nombre_fichero_w= nombre_fichero_pal)
    mat_cn,matriz_pvalues = calcular_graph_cn(listas,lista_palabras,2,4,0.05,'medias')
    #matriz_pvalues=mat_cn
    # Contamos el número de enlaces significativos
    numero_enlaces = len(np.where(matriz_pvalues>0.95)[0])/2

    # Contamos bigrams presentes
    cont_list=list()
    lon=list()
    for l in listas:
        lon.append(len(l))
        cont=0
        for ix,w1 in enumerate(l[0:-1]):
            w2 = l[ix+1]
            fila = lista_palabras.index(w1)
            columna = lista_palabras.index(w2)
            if matriz_pvalues[fila,columna]>th:
                cont+=1
        cont_list.append(cont)
    data = np.asarray(cont_list)
    if mean_lon is None:
        x = np.asarray(lon)-np.mean(lon)
    else:
        x = np.asarray(lon)-mean_lon
    y=np.asarray(cont_list)
    if slope is None:
        # Ajuste lineal
        slope, intercept, r_value, p_value, std_err = linregress(x, y)
    y_hat = np.round(y - x * slope).astype(int)
    y_hat = y - x * slope
    data = y_hat
    
    mu = np.mean(data)
    sigma = np.std(data)
    x = np.linspace(0, max(data), 100)
        
    pdf = norm.pdf(x, mu, sigma)
    # Trazar el histograma y la curva
    #plt.hist(data, bins=20, density=True, alpha=0.6, color='gray', label='Datos')
    plt.figure()
    plt.hist(data, bins=np.arange(-0.5, np.round(max(data))+1, 1), density=True, alpha=0.6, color='gray', edgecolor='black', label='Datos')

    plt.plot(x, pdf, label=f'Distribución Normal ($\mu={mu:.2f}, \sigma={sigma:.2f}$)')
    
    if sintetica:
        x = np.linspace(0, dist_train[0]*2, 100)
        pdf_t = norm.pdf(x, dist_train[0], dist_train[1])
        print(dist_train)
        plt.title("Distribución del nº de bigrams relevantes detectados en las listas sintéticas")
        plt.plot(x, pdf_t, label=f'Distribución Normal entrenamiento ($\mu={dist_train[0]:.2f}, \sigma={dist_train[1]:.2f}$)')
    else:
        plt.title("Distribución del nº de bigrams relevantes detectados en las listas de entrenamiento")
    plt.legend()
    plt.show()

    # Realizar el test KS con la normal ajustada
    result = kstest(data, lambda x: norm.cdf(x, loc=mu, scale=sigma))

    print(f"P-valor test KS: {result.pvalue:.4f}")
    if result.pvalue > 0.05:
        print("No se puede rechazar la hipótesis nula: los datos pueden representarse por la normal.")
    else:
        print("Se rechaza la hipótesis nula: los datos no se ajustan bien a una distribución normal.")
    return mu,sigma,np.mean(lon),slope
        
def evaluar_modelo(mat_pesos,destino_salto,p_salto_v,listas_train,listas_test,lista_palabras,n_set):
    resultados = list()
    # Calculamos la matriz de salto
    mat_trans_salto=construir_matriz_transicion(p_salto_v,destino_salto,mat_pesos)
    # Evaluamos la lista de entrenamiento
    a,b = evaluar_LL(lista_palabras,listas_train,mat_trans_salto)
    total_palabras = sum([len(l) for l in listas_train])
    resultados.append(a/total_palabras)
    # Adaptamos las listas de test.
    listas_adaptadas,t,o = adaptar_nuevas_listas(listas_train,listas_test)
    a,_=evaluar_LL(lista_palabras,listas_adaptadas,mat_trans_salto)
    total_palabras = sum([len(l) for l in listas_test])
    resultados.append(a/total_palabras)
    # Limpiamos la matriz de pesos de palabras inalcanzables:
    mat_sin_salto = eliminar_estado_salto(mat_trans_salto)
    validos = np.where(np.sum(mat_sin_salto,axis=1)>0)
    mat_pesos_limpia = mat_pesos[np.ix_(validos[0],validos[0])]
    lista_palabras_limpia = [p for ix,p in enumerate(lista_palabras) if ix in validos[0]]
    destino_salto_limpia = destino_salto[validos]
    p_salto_v_limpia = p_salto_v[validos]
    # Calculamos la matriz de salto para generar listas sinteticas
    mat_trans_limpia=construir_matriz_transicion(p_salto_v_limpia,
                                                destino_salto_limpia,mat_pesos_limpia)
    # Generamos listas sintéticas:
    listas_sinteticas = list()
    for i in range(10):
        for l in listas_train:
            listas_sinteticas.append(generar_secuencia(mat_trans_limpia, len(l),lista_palabras_limpia))
    # Comparamos longitud: ¿Cuantas palabras genera? 
    mu_lon,sigma_lon = analisis_cantidad(listas_sinteticas)
    # Comparamos aparicion ¿Qué palabras genera? Verosimilitud contra aparicion ponderada con el número de palabras (la probabilidad de las últimas tiende a ser menor)
    mu_aparicion_t,sigma_aparicion_t,lon_media,slope = analisis_aparicion(listas_train)
    mu_aparicion,sigma_aparicion,lon_media,slope = analisis_aparicion(listas_sinteticas,slope=slope,mean_lon=lon_media,
                                                                      dist_train=(mu_aparicion_t,sigma_aparicion_t))
    # Cómo las asocia
    mu_bigram_t,sigma_bigram_t,lon_media,slope_bigram = analisis_coocurrencia(listas_train,n_set,0.95)
    mu_bigram,sigma_bigram,lon_media,slope_bigram = analisis_coocurrencia(listas_sinteticas,n_set,0.95,slope=slope_bigram,
                                                                          mean_lon=lon_media,dist_train=(mu_bigram_t,sigma_bigram_t))
    resultados=resultados+[mu_lon,sigma_lon,mu_aparicion,sigma_aparicion,mu_bigram,sigma_bigram]
    return resultados,listas_sinteticas

def anadir_etiquetas_aristas(G,lista_palabras,mat_trans_salto):        
    edge_label=list()
    for e in G.edges:
        fila=lista_palabras.index(e[0])+1
        columna = lista_palabras.index(e[1])+1
        if e[0]>e[1]:
            label = str(round(mat_trans_salto[fila,columna]*100))+'/'+str(round(mat_trans_salto[columna,fila]*100))
        else:
            label = str(round(mat_trans_salto[columna,fila]*100))+'/'+str(round(mat_trans_salto[fila,columna]*100))
        edge_label.append(label)
        G[e[0]][e[1]]['label'] = label
    return G
        
def anadir_etiquetas_nodos(G,lista_palabras,mat_trans_salto=None):
    for n in G.nodes:
        if mat_trans_salto is not None:
            ix = lista_palabras.index(n)+1
            ps = str(round(100*mat_trans_salto[ix,0],1))
            pd = str(round(100*mat_trans_salto[0,ix],1))
            label = ps+'\n'+n+'\n'+pd
        else:
            label = n
        G.nodes[n]['label']=label
    return G
        
def generar_matriz_bigrams(lista_palabras,listas,modo='undirected'):
    n_palabras = len(lista_palabras)
    bi_mats = np.zeros((n_palabras,n_palabras))
    mat_dist =calcularMatDist(lista_palabras,listas)
    for ix1,w1 in enumerate(lista_palabras):
        for ix2,w2 in enumerate(lista_palabras):
            if w1!=w2:
                distancias = mat_dist[ix1,ix2,:]
                if modo == 'undirected':
                    bi_mats[ix1,ix2]=sum(abs(distancias)==1)
                else:
                    bi_mats[ix1,ix2]=sum(distancias==1)
    return bi_mats

def procesar_matriz_bigrams(matriz_pvalues,mat_bigrams,umbral_p):
    n_palabras = mat_bigrams.shape[0]
    mat_validos = np.ones(matriz_pvalues.shape)
    mat_validos[np.where(matriz_pvalues<umbral_p)]=0
    pct_mats = np.zeros(mat_bigrams.shape)
    bi_salto = np.zeros((n_palabras,1))
    for fila in range(n_palabras):
        vecinos = np.where(mat_validos[fila,:]>0)
        resto = np.where(mat_validos[fila,:]==0)
        pct_mats[fila,vecinos]=mat_bigrams[fila,vecinos]/np.sum(mat_bigrams[fila,:])
        if np.sum(mat_bigrams[fila,:])!=0:
            bi_salto[fila,0]=np.sum(mat_bigrams[fila,resto])/np.sum(mat_bigrams[fila,:])
        else:
            bi_salto[fila,0]=1
    return pct_mats, bi_salto[:,0]

def calcular_RMSE_bigramsCN(listas,listas_sinteticas,lista_palabras):
    mat_cn,c,l,p = calcular_graph_cn(listas,lista_palabras,2,4,0.05)
    mat_dist = calcularMatDist(lista_palabras,listas)
    mat_dist_sintetica = calcularMatDist(lista_palabras,listas_sinteticas)
    cont=list()
    cont_sint=list()
    
    edge_list=list()
    for ix,w1 in enumerate(lista_palabras):
        for jx, w2 in enumerate(lista_palabras):
            if (mat_cn[ix,jx]>0):
                edge_list.append((w1,w2))
                cont.append(np.sum(abs(mat_dist[ix,jx,:])==1))
                cont_sint.append(np.sum(abs(mat_dist_sintetica[ix,jx,:])==1))
    b_orig = np.asarray(cont)/len(listas)
    b_sint = np.asarray(cont_sint)/len(listas_sinteticas)
    rmse = np.sqrt(np.mean((b_orig-b_sint)**2))
    return {'edges':edge_list,
            'original':b_orig,
            'sintetica':b_sint,
            'rmse':rmse}
                
def poisson_binomial_pmf(probs):
    """Calcula la distribución de probabilidad del número de éxitos en una Poisson Binomial."""
    n = len(probs)
    # Vector de probabilidades inicializado con P(X=0) = 1, el resto 0
    pmf = np.zeros(n + 1)
    pmf[0] = 1  

    for p in probs:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= (1 - p)

    return pmf  

def min_anomalous_successes(pmf, alpha):
    """
    Encuentra el número mínimo de éxitos que se considera anómalo con nivel de significancia alpha.

    Parámetros:
        pmf (array-like): Distribución de probabilidad del número de éxitos.
        alpha (float): Nivel de significancia (por ejemplo, 0.05).

    Retorna:
        int: El menor número de éxitos k tal que P(X ≥ k) ≤ alpha.
    """
    p_cola = 1.0  # Probabilidad acumulada inicial
    for k in range(len(pmf)):
        p_cola = np.sum(pmf[k:])  # Probabilidad acumulada en la cola superior
        if p_cola <= alpha:
            return k  # Devuelve el primer k donde P(X ≥ k) ≤ alpha
    return None  # Retorna None si no hay valores anómalos para este alpha

from scipy.stats import beta, binomtest

def clopper_pearson_interval(k, n, alpha):
    """
    Calcula el intervalo de confianza exacto de Clopper-Pearson para la proporción p.
    
    Parámetros:
      - k: número de éxitos observados.
      - n: número total de experimentos.
      - alpha: nivel de significancia (por ejemplo, 0.05 para un intervalo del 95%).
      
    Retorna:
      Una tupla (lower, upper) que es el intervalo de confianza para p.
    """
    if k == 0:
        lower = 0.0
    else:
        lower = beta.ppf(alpha/2, k, n - k + 1)
    if k == n:
        upper = 1.0
    else:
        upper = beta.ppf(1 - alpha/2, k + 1, n - k)
    return lower, upper

def exact_binomial_pvalue(k, n, p0, alternative='grater'):
    """
    Realiza una prueba exacta binomial para la hipótesis:
      H0: p = p0
      
    Parámetros:
      - k: número de éxitos observados.
      - n: número total de experimentos.
      - p0: probabilidad de éxito bajo H0.
      - alternative: 'two-sided', 'greater' o 'less'.
      
    Retorna:
      El p-value de la prueba.
    """
    test = binomtest(k, n, p0, alternative=alternative)
    return test.pvalue

def calcular_probabilidad_distancias(listas,pal1,pal2):
    # Calculamos la longitud de las listas que contienen las dos palabras y su media
    nW = [len(l) for ix,l in enumerate(listas)]
    avg_lon = np.mean(nW)
    # Calculamos la frecuaencia de aparicion de las palabras:
    f1 = sum([1 for l in listas if pal1 in l])/len(listas)
    f2 = sum([1 for l in listas if pal2 in l])/len(listas)
    # Calculamos la probabilidad de estar en una lista en función de la longitud de la lista
    pr_mat = np.zeros((len(listas),max(nW)))
    for fila,l in enumerate(listas):
        for d in range(1,len(l)):
            pr1 = (1-(1-f1)**(len(l)/avg_lon))
            pr2 = (1-(1-f2)**(len(l)/avg_lon))
            pr_c = 2*(len(l)-d)/(len(l)*(len(l)-1))
            pr_ag = pr1 * pr2 * pr_c
            pr_mat[fila, d-1] = pr_ag
    return pr_mat
def calcular_probabilidad_distancias_medias(listas,pal1,pal2):
    # Calculamos la longitud de las listas que contienen las dos palabras y su media
    nW = [len(l) for ix,l in enumerate(listas)]
    avg_lon = np.mean(nW)
    # Calculamos la frecuaencia de aparicion de las palabras:
    f1 = sum([1 for l in listas if pal1 in l])/len(listas)
    f2 = sum([1 for l in listas if pal2 in l])/len(listas)
    # Calculamos la probabilidad de estar en una lista en función de la longitud de la lista
    pr_mat = np.zeros((len(listas),max(nW)))
    for fila,l in enumerate(listas):
        for d in range(1,len(l)):
            pr1 = f1
            pr2 = f2
            pr_c = 2*(avg_lon-d)/(avg_lon*(avg_lon-1))
            pr_ag = pr1 * pr2 * pr_c
            pr_mat[fila, d-1] = pr_ag
    return pr_mat
def calcular_probabilidad_distancias_solo(listas,pal1,pal2):
    # Purgamos las listas que no tienen las dos palabras:
    listas_red = [l for l in listas if (pal1 in l) & (pal2 in l)]
    
    # Calculamos la longitud de las listas que contienen las dos palabras y su media
    nW = [len(l) for ix,l in enumerate(listas_red)]
    avg_lon = np.mean(nW)
    # Calculamos la frecuaencia de aparicion de las palabras:
    f1 = sum([1 for l in listas if pal1 in l])/len(listas)
    f2 = sum([1 for l in listas if pal2 in l])/len(listas)
    # Calculamos la probabilidad de estar en una lista en función de la longitud de la lista
    pr_mat = np.zeros((len(listas_red),max(nW)))
    for fila,l in enumerate(listas_red):
        for d in range(1,len(l)):
            pr1 = (1-(1-f1)**(len(l)/avg_lon))
            pr2 = (1-(1-f2)**(len(l)/avg_lon))
            pr_c = 2*(len(l)-d)/(len(l)*(len(l)-1))
            pr_ag = 1 * 1 * pr_c
            pr_mat[fila, d-1] = pr_ag
    return pr_mat
def calcular_graph_cn(listas,lista_palabras,w,f,c,metodo):
    # Obtenemos la ventana: Si es un número representa el máximo de distancia
    # Si es una lista es directamente las distancias que queremos tener en cuenta
    if type(w)==int:
        window = list(range(1,w+1))
    else:
        window = w
    # Calculamos la matriz de distancias
    matDist = calcularMatDist(lista_palabras,listas)
    # Inicializamos la matriz de p_values
    mat_p = np.ones((len(lista_palabras),len(lista_palabras)))
    # Recorremos cada par de palabras
    for ix,pal1 in enumerate(lista_palabras):
        for pal2 in lista_palabras[ix+1:]:
            # Obtenemos la coordenada del par de palabras
            row = ix
            col = lista_palabras.index(pal2)
            # Obtenemos el vector de distancias entre palabras
            distancias = matDist[lista_palabras.index(pal1),lista_palabras.index(pal2),:]
            # Calculamos las coocurrencias dentro de la ventana
            cooc_w=sum([1 for d2 in distancias if abs(d2) in window])  
            # Para validar el link hace falta al menos f coocurrencias
            if cooc_w >= f:
                if metodo=='exacto':
                    pr_mat = calcular_probabilidad_distancias(listas,pal1,pal2)
                elif metodo == 'medias':
                    pr_mat = calcular_probabilidad_distancias_medias(listas,pal1,pal2)
                elif metodo == 'solo':
                    pr_mat = calcular_probabilidad_distancias_solo(listas,pal1,pal2)
                elif metodo == 'directed':
                    pr_mat_A = calcular_probabilidad_distancias_medias(listas,pal1,pal2)
                    pr_mat_B = calcular_probabilidad_distancias_medias(listas,pal2,pal1)
                    pmf_A = poisson_binomial_pmf(np.sum(pr_mat_A[:,[w-1 for w in window]],axis=1))
                    pmf_B = poisson_binomial_pmf(np.sum(pr_mat_A[:,[w-1 for w in window]],axis=1))
                    p_value_A = np.sum(pmf_A[cooc_w:])
                    p_value_B = np.sum(pmf_B[cooc_w:])
                    mat_p[row,col] = p_value_A
                    mat_p[col,row] = p_value_B
                if metodo != 'directed':
                    pmf = poisson_binomial_pmf(np.sum(pr_mat[:,[w-1 for w in window]],axis=1))
                    p_value = np.sum(pmf[cooc_w:])
                    mat_p[row,col] = p_value
                    mat_p[col,row] = p_value
    mat_ady = mat_p<c/2
    return mat_ady.astype(int),mat_p

def generar_graph_FE(listas,lista_palabras):
    matriz_binaria = np.zeros((len(lista_palabras),len(lista_palabras)))
    for l in listas:
        row = lista_palabras.index(l[0])
        col = lista_palabras.index(l[1])
        matriz_binaria[row,col]=1
        matriz_binaria[col,row]=1
    return matriz_binaria

def generar_graph_NRW(listas,lista_palabras):
    matriz_binaria = np.zeros((len(lista_palabras),len(lista_palabras)))
    for l in listas:
        for ix,w in enumerate(l[:-1]):
            row = lista_palabras.index(l[ix])
            col = lista_palabras.index(l[ix+1])
            matriz_binaria[row,col]=1
            matriz_binaria[col,row]=1
    return matriz_binaria

def ajustar_normal_discretizada(datos):
    # Calcular la media y desviación estándar del primer conjunto de datos
    mu = np.mean(datos)
    sigma = np.std(datos)
    
    # Definir los posibles valores de x (por ejemplo, los valores enteros)
    x = np.arange(1, np.max(datos) + 5)
    
    # Calcular las probabilidades de la distribución normal discretizada
    probs = norm.cdf(x + 0.5, mu, sigma) - norm.cdf(x - 0.5, mu, sigma)
    
    # Normalizar las probabilidades para asegurarnos que sumen 1
    probs /= probs.sum()
    
    return mu, sigma, x, probs
from scipy.stats import percentileofscore
def test_KS_discreto(datos,n_words,probs,n=1000):
    data_len = len(datos)
    #Calculamos la CDF teórica
    cdf = np.cumsum(probs)
    D=list()
    for i in range(n):
        discrete_samples = np.random.choice(n_words, size=data_len, p=probs)
        pdf_random = np.array([sum(discrete_samples == v) for v in n_words])/data_len
        cdf_random = np.cumsum(pdf_random)
        D.append(max(abs(cdf_random-cdf)))
    pdf_real = np.array([sum(datos == v) for v in n_words])/data_len
    cdf_real = np.cumsum(pdf_real)
    D_real = max(abs(cdf_real-cdf))
    percentil = percentileofscore(D, D_real, kind="rank")
    return 1-percentil/100, D, D_real

from scipy.stats import beta, kstest
def test_KS_discreto_beta(datos_reales,alpha, beta_param,n=1000,vis = False):
    # Definimos la CDF teórica de la Beta ajustada para usar en el test KS
    cdf_beta = lambda x: beta.cdf(x, alpha, beta_param)
    # Calculamos el estadístico KS para los datos reales comparándolos con la CDF de la Beta ajustada
    ks_stat_real, pval_real = kstest(datos_reales, cdf_beta)
    ks_stat_real = ks_stat_real*len(datos_reales)**0.5
    print(f"Estadístico KS de los datos reales: {ks_stat_real:.3f}")
    # Número de simulaciones
    n_sim = n
    ks_stats_sim = np.empty(n_sim)
    # Simulamos n_sim muestras del mismo tamaño que los datos reales a partir de la Beta ajustada
    for i in range(n_sim):
        sim_data = beta.rvs(alpha, beta_param, size=len(datos_reales))
        # Calculamos el KS para cada muestra simulada contra la CDF de la Beta ajustada
        ks_stats_sim[i], _ = kstest(sim_data, cdf_beta)
        ks_stats_sim[i]=ks_stats_sim[i]*len(datos_reales)**0.5
    # Calculamos el p-value como la proporción de simulaciones cuyo estadístico KS es mayor o igual
    p_value_sim = np.mean(ks_stats_sim >= ks_stat_real)
    print(f"P-value (simulado): {p_value_sim:.3f}")
    # Opcional: visualizar la distribución de los estadísticos KS simulados y marcar el de los datos reales
    if vis:
        plt.hist(ks_stats_sim, bins=30, alpha=0.7, label="Simulaciones KS")
        plt.axvline(ks_stat_real, color='r', linestyle='--', linewidth=2, label="KS real")
        plt.xlabel("Estadístico KS")
        plt.ylabel("Frecuencia")
        plt.legend()
        plt.show()
    return p_value_sim

def beta_mode(alpha, beta_param):
    """Calcula el modo de una distribución Beta(alpha, beta_param)"""
    if alpha > 1 and beta_param > 1:
        return (alpha - 1) / (alpha + beta_param - 2)
    return None  # El modo no está definido en el intervalo abierto si alpha o beta_param <= 1

import numpy as np
from scipy.stats import beta

def shortest_credible_interval(a, b, alpha=0.75, resolution=10000):
    """Devuelve el intervalo más corto (SCI) que contiene la masa de probabilidad dada"""
    dist = beta(a, b)
    
    x = np.linspace(0, 1, resolution)
    cdf_vals = dist.cdf(x)

    # Para cada punto de inicio, buscar dónde termina el intervalo con masa alpha
    min_width = 1.0
    interval = (0, 1)
    for i in range(resolution):
        start = x[i]
        end_prob = cdf_vals[i] + alpha
        if end_prob > 1:
            break
        # encontrar el punto final más cercano
        j = np.searchsorted(cdf_vals, end_prob)
        if j >= resolution:
            break
        width = x[j] - x[i]
        if width < min_width:
            min_width = width
            interval = (x[i], x[j])
    
    return interval

def crear_lista_sintetica(mat_trans_salto,dist,mat_bin,listas_train,lista_palabras):
    # Limpiamos la matriz de pesos de palabras inalcanzables:
    mat_sin_salto = eliminar_estado_salto(mat_trans_salto)
    validos = np.where(np.sum(mat_sin_salto,axis=1)>0)
    mat_pesos_limpia = mat_bin[np.ix_(validos[0],validos[0])]
    lista_palabras_limpia = [p for ix,p in enumerate(lista_palabras) if ix in validos[0]]
    destino_salto_limpia = dist[validos]
    p_salto_v_limpia = mat_trans_salto[1:,0][validos]
    # Calculamos la matriz de salto para generar listas sinteticas
    mat_trans_limpia=construir_matriz_transicion(p_salto_v_limpia,
                                                destino_salto_limpia,mat_pesos_limpia)
    # Generamos listas sintéticas:
    listas_sinteticas = list()
    for l in listas_train:
        listas_sinteticas.append(generar_secuencia(mat_trans_limpia, len(l),lista_palabras_limpia))
    return listas_sinteticas
    
def tamano_nodos(aparicion,min,alpha):
    diametro_nodos = min+(alpha*aparicion).astype(int)
    return diametro_nodos
    
from scipy.stats import beta
def evaluacion_final(mat_trans_salto,lista_palabras,listas):
     # Calculamos la neg-LL promedio
    a,b = evaluar_LL(lista_palabras,listas,mat_trans_salto)
    
    total_palabras = sum([len(l) for l in listas])
    prob_global=np.exp(-a/total_palabras)
    
    # Calculamos las probabilidad de transicion media de cada lista:
    nll = np.array([np.exp(-sum(lb)/len(lb)) for lb in b])
    if np.isinf(a):
        return {'Raw':nll,
            'Global':0,
            'Datos':np.array([0,0,0,0,0,0]),
            'Grafica':[0,0,0,0]
            }
    alpha, beta_param, loc, scale = beta.fit(nll, floc=0, fscale=1)
    p_value = test_KS_discreto_beta(nll,alpha, beta_param, n=1000, vis=False)
    moda = beta_mode(alpha, beta_param)
    SCI = shortest_credible_interval(alpha, beta_param, alpha=0.75)
    bins = np.linspace(0,0.1,51)
    a,b = np.histogram(nll,bins=bins,density=True)
    x = np.linspace(0.001,0.099,50)
    probs = beta.pdf(x, alpha, beta_param)
    return {'Raw':nll,
            'Global':prob_global,
            'Datos':np.array([p_value,alpha,beta_param,SCI[0],moda,SCI[1]]),
            'Grafica':[x,probs,b,a]
            
            }

def label_edges(G,lista_palabras,mat_trans_salto):
    for e in G.edges:
        fila=lista_palabras.index(e[0])+1
        columna = lista_palabras.index(e[1])+1
        a = str(round(mat_trans_salto[fila,columna]*100))
        b = str(round(mat_trans_salto[columna,fila]*100))
        if e[0]<e[1]:
            label=a+'/'+b
        elif e[0]>e[1]:
            label=b+'/'+a
        else:
            label = b
        G[e[0]][e[1]]['label'] = label
    return G

def label_nodes(G,lista_palabras,mat_trans_salto):
    for n in G.nodes:
        ix = lista_palabras.index(n)+1
        ps = str(round(100*mat_trans_salto[ix,0],1))
        pd = str(round(100*mat_trans_salto[0,ix],1))
        label = ps+'\n'+n+'\n'+pd
        G.nodes[n]['label']=label
    return G

def evaluar_aparicion(listas,listas_train,lista_palabras):
    aparicion = calcular_aparicion(listas_train,lista_palabras)
    l_sint = np.array([len(l) for l in listas])
    avg_lon = np.mean(l_sint)
    l_nll = np.zeros(len(l_sint))
    listas_adaptadas,_,_ = adaptar_nuevas_listas(listas_train,listas)
    for ix,l in enumerate(listas_adaptadas):
        lon_l = len(l)
        probs = np.zeros(lon_l)
        for jx,w in enumerate(l):
            f1 = aparicion[lista_palabras.index(w)]
            probs[jx] = (1-(1-f1)**(lon_l/avg_lon))
        l_nll[ix] = np.sum(-np.log(probs))/lon_l
    probs_nll_sint = np.exp(-l_nll)
    return probs_nll_sint

def normalized_bigrams(listas,lista_palabras,rel_mat,slope,avg_lon):
    
    num_bigrams = np.zeros(len(listas))
    lon = np.zeros(len(listas))
    for jx,l in enumerate(listas):
        bigram_count=0
        lon[jx] = len(l)
        for ix,w1 in enumerate(l[0:-1]):
            w2 = l[ix+1]
            f = lista_palabras.index(w1)
            c = lista_palabras.index(w2)
            if rel_mat[f,c]==1:
                bigram_count+=1
        num_bigrams[jx]=bigram_count
    x = np.asarray(lon)
    y = num_bigrams
    y_hat = y - (x-avg_lon) * slope
    return y_hat

def analizar_sexo_gll(l_p,l_tr,l_t,l_t_X,l_tr_X,modo='undirected'):
    matriz_pesos = generar_matriz_bigrams(l_p,l_tr,modo='undirected')

    # Inicializamos la probabilidad de salto a 0
    p_salto_v = np.zeros(len(l_p))
    # Calculamos la aparicion para la distribucion del salto
    aparicion = calcular_aparicion(l_tr,l_p)
    # Calculamos la matriz de enlaces relevantes
    CN_mat,CN_pvalues = calcular_graph_cn(l_tr,l_p,2,3,0.05,'medias')
    # Eliminamos los pesos no relevantes
    matriz_pesos_rest = matriz_pesos*CN_mat
    # Calculamos la probabilidad de salto
    for row2 in range(len(l_p)):
        if np.sum(matriz_pesos[row2,:])==0:
            p_salto_v[row2]=1
        else:
            p_salto_v[row2]=(np.sum(matriz_pesos[row2,:])-np.sum(matriz_pesos_rest[row2,:]))/np.sum(matriz_pesos[row2,:])
    matriz_pesos = matriz_pesos_rest 
    # Calculamos la matriz de transición
    mat_trans_salto=construir_matriz_transicion(p_salto_v,aparicion,matriz_pesos)
    # Evaluamos los datos de entrenamiento
    data_train = evaluacion_final(mat_trans_salto,l_p,l_tr)
    # Modificamos las listas de validación para adaptar las palabras idiosincráticas
    listas_adaptadas,_,_ = adaptar_nuevas_listas(l_tr,l_t)
    # Evaluamos los datos de test
    data_test = evaluacion_final(mat_trans_salto,l_p,listas_adaptadas)
    # Evaluamos los datos de test del otro sexo
    listas_adaptadas_2,_,_ = adaptar_nuevas_listas(l_tr,l_t_X)
    data_test_2 = evaluacion_final(mat_trans_salto,l_p,listas_adaptadas_2)
    listas_adaptadas_2,_,_ = adaptar_nuevas_listas(l_tr,l_tr_X)
    data_test_3 = evaluacion_final(mat_trans_salto,l_p,listas_adaptadas_2)
    return data_train,data_test,data_test_2,data_test_3,mat_trans_salto

def datos_norma_bigrams(rel_mat,listas_train_1,lista_palabras_1):
    num_bigrams = np.zeros(len(listas_train_1))
    lon = np.zeros(len(listas_train_1))
    for jx,l in enumerate(listas_train_1):
        bigram_count=0
        lon[jx] = len(l)
        for ix,w1 in enumerate(l[0:-1]):
            w2 = l[ix+1]
            f = lista_palabras_1.index(w1)
            c = lista_palabras_1.index(w2)
            if rel_mat[f,c]==1:
                bigram_count+=1
        num_bigrams[jx]=bigram_count
    x = np.asarray(lon)
    y = num_bigrams
    from scipy.stats import linregress
    from scipy.stats import linregress, pearsonr
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    avg_lon = np.mean([len(l) for l in listas_train_1])
    return slope, avg_lon

def expected_first_passage_time(P, i, j):
    """
    Calcula el tiempo esperado para alcanzar el estado j desde el estado i 
    en una cadena de Markov con matriz de transición P.
    
    Args:
        P (ndarray): Matriz de transición (n x n).
        i (int): Estado de origen.
        j (int): Estado de destino.
    
    Returns:
        float: Tiempo esperado de primer paso de i a j.
    """
    n = P.shape[0]
    
    if i == j:
        # Calcular tiempo de recurrencia desde j a j
        # m_jj = 1 + sum_{k != j} P[j,k] * m_kj
        # sistema en m_kj con k != j
        indices = [k for k in range(n) if k != j]
        A = np.eye(n - 1) - P[np.ix_(indices, indices)]
        b = np.ones(n - 1)
        m = solve(A, b)
        return 1 + np.dot(P[j, indices], m)
    
    else:
        # m_ij = 1 + sum_{k != j} P[i,k] * m_kj
        # sistema en m_kj con k != j
        indices = [k for k in range(n) if k != j]
        A = np.eye(n - 1) - P[np.ix_(indices, indices)]
        b = np.ones(n - 1)
        m = solve(A, b)
        
        # Buscar posición de i en el sistema reducido
        if i == j:
            raise ValueError("Esto ya se trató en el bloque anterior")
        elif i == j:
            raise ValueError("Este caso no tiene sentido")
        elif i in indices:
            idx = indices.index(i)
            return 1 + np.dot(P[i, indices], m)
        else:
            # Si i == j ya fue manejado antes, pero si i == j no está en indices,
            # entonces i = j, lo cual no debería pasar aquí.
            return 1 + np.dot(P[i, indices], m)

def expected_first_passage_time_to_targets(P, source, targets):
    """
    Calcula el tiempo esperado de primera visita desde un nodo source
    a cualquiera de los nodos en el conjunto targets, en una cadena de Markov.

    Parámetros:
    - P: matriz de transición (numpy array de tamaño NxN)
    - source: índice del nodo de origen
    - targets: conjunto o lista de índices de nodos destino

    Retorna:
    - Valor esperado del número de pasos hasta llegar por primera vez a uno de los targets
    """

    n = P.shape[0]
    targets = set(targets)

    # Casos triviales
    if source in targets:
        return 0.0

    # Identificar nodos no objetivo
    non_targets = [i for i in range(n) if i not in targets]

    # Extraer la submatriz correspondiente a nodos no objetivo
    Q = P[np.ix_(non_targets, non_targets)]

    # Vector de índices que mapean el nodo source al sistema reducido
    idx_map = {state: i for i, state in enumerate(non_targets)}

    if source not in idx_map:
        # El nodo origen es un target, ya tratado
        return 0.0

    # Resolver el sistema: (I - Q) * h = 1
    I = np.eye(len(Q))
    b = np.ones(len(Q))

    try:
        h = np.linalg.solve(I - Q, b)
    except np.linalg.LinAlgError:
        raise ValueError("La matriz (I - Q) no es invertible. La cadena puede no ser absorbente respecto a los destinos.")

    return h[idx_map[source]]


def expected_hitting_time_without_forbidden(P, source, targets, forbidden):
    """
    Calcula el tiempo esperado de primer paso desde 'source' hasta cualquiera de 'targets',
    evitando nodos en 'forbidden'. Si no hay camino posible, devuelve np.inf.
    """
    n = P.shape[0]
    targets = set(targets)
    forbidden = set(forbidden)

    if source in forbidden:
        return np.inf
    if source in targets:
        return 0.0

    # Estados permitidos
    allowed_states = [i for i in range(n) if i not in forbidden]
    state_idx = {s: i for i, s in enumerate(allowed_states)}
    
    # Grafo dirigido para comprobar conectividad
    G = nx.DiGraph()
    for i in allowed_states:
        for j in allowed_states:
            if P[i, j] > 0:
                G.add_edge(i, j)
    
    if not any(nx.has_path(G, source, t) for t in targets if t in allowed_states):
        return np.inf  # No hay camino posible sin pasar por nodos prohibidos

    # Construcción de matriz P restringida
    k = len(allowed_states)
    P_sub = np.zeros((k, k))
    for i in allowed_states:
        total_prob = sum(P[i, j] for j in allowed_states)
        if total_prob == 0:
            continue
        for j in allowed_states:
            P_sub[state_idx[i], state_idx[j]] = P[i, j] / total_prob

    target_idx = set(state_idx[t] for t in targets if t in allowed_states)
    non_abs_idx = [i for i in range(k) if i not in target_idx]
    
    Q = P_sub[np.ix_(non_abs_idx, non_abs_idx)]
    I = np.eye(len(Q))
    b = np.ones(len(Q))
    
    h = np.linalg.solve(I - Q, b)
    return h[non_abs_idx.index(state_idx[source])]

def dibujar_grafo_comunidades(mat,lista_palabras,comms,a,b,c,nombres_comunidades,fs=8):
    # Calculamos la distribucion estacionaria
    mat_sin = eliminar_estado_salto(mat)
    estacionaria = calcular_distribucion_estacionaria(mat_sin)
    # Calculamos las probabilidades de transición entre comunidades y a salto:
    n_comm=len(comms)
    evolucion = np.zeros((n_comm,n_comm))
    p_destino = np.zeros(n_comm)
    for j,l_c in enumerate(comms):
        aux_est =np.array([0]+[e*(w in l_c) for e,w in zip(estacionaria,lista_palabras)])
        aux_est = aux_est/np.sum(aux_est)
        one_step = aux_est@mat
        for i,l_c2 in enumerate(comms):
            evolucion[j,i]=np.sum(np.array([e*(w in l_c2) for e,w in zip(one_step[1:],lista_palabras)]))
        p_destino[j] = np.sum(np.array([e*(w in l_c) for e,w in zip(mat[0,1:],lista_palabras)]))
    # Construimos matriz de transicion al resto de nodos
    A = np.hstack([np.zeros(1),p_destino,(1-np.sum(p_destino))*np.ones(1)])
    B = np.hstack([1-np.sum(evolucion,axis=1, keepdims=True),evolucion,np.zeros((9,1))])
    C = np.hstack([np.ones(1),np.zeros(10)])
    mat_com = np.vstack([A,B,C])
    # Calculamos el tamño de nodo:
    estacionaria_comm_1 = np.array([sum([a for a,w in zip(estacionaria,lista_palabras) if w in comm]) for comm in comms])
    diametro_nodos = cg.tamano_nodos(estacionaria_comm_1,200,5000)
    # Esta matriz debe representarse entera y tiene autotransiciones
    # Vamos a hacer primero un grafo sencillo.
    G = generar_grafo(nombres_comunidades,mat_com)
    len_edge=[a,b]
    len_unc = c
    L = computeArticulo.normalizar_longitudes(G,len_edge[0],len_edge[1],len_unc)
    plt.ion()
    plt.figure(figsize=(12, 12))
    pos = nx.kamada_kawai_layout(G,dist = L)
    nx.draw(G,node_size=diametro_nodos)
    #nx.draw(G, pos, with_labels=False, node_size=node_sizes, node_color=node_colors, 
    #    font_size=10, font_color='black', font_weight='bold', edge_color='gray',alpha = 0.6)
    """
    # Calculamos la aparicion para el tamaño de las comunidades
    aparicion_1 = calcular_aparicion(listas_train_1,lista_palabras_1)
    aparicion_comm_1 = [sum([a for a,w in zip(aparicion_1,lista_palabras_1) if w in comm]) for comm in comms]
    diametro_nodos = tamano_nodos(aparicion_comm_1,2000,6000)
    G_1 = generar_grafo(nombres_comunidades[1:],matriz_pesos>0)

    
    # Supongamos que tienes un vector conocido con los tamaños de los nodos
    if len(node_sizes) == 0:
        node_sizes = np.random.rand(G.number_of_nodes()) * 1000  # Ejemplo de vector de tamaños

    # Añade o actualiza el tamaño de los nodos
    #for i, size in enumerate(node_sizes):
    #    G.nodes[lista_palabras[i]]['size'] = size
    tam_nodo=[500,5000]
    len_edge=[a,b]
    k_edge=[1000,1000]
    width_edge=[1,20]
    len_unc = c
    L = computeArticulo.normalizar_longitudes(G,len_edge[0],len_edge[1],len_unc)
    plt.ion()
    plt.figure(figsize=(12, 12))
    pos = nx.kamada_kawai_layout(G,dist = L,pos=initial)
    #pos = nx.spring_layout(G, weight='weight',k=0.5)
    
    nx.draw(G, pos, with_labels=False, node_size=node_sizes, node_color=node_colors, 
        font_size=10, font_color='black', font_weight='bold', edge_color='gray',alpha = 0.6)
    # Dibujar labels en las aristas
    edge_labels = nx.get_edge_attributes(G, 'label')  # Obtener los labels
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='black',font_size=fs,
                                 bbox=dict(facecolor='none', edgecolor='none', alpha=0))
    # Obtener las etiquetas de los nodos
    node_labels = nx.get_node_attributes(G, 'label')

    # Dibujar las etiquetas de los nodos
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=fs, font_color='black')
    if lista_palabras is not None:
        R = 1.2*max([pos[p][0]**2+pos[p][1]**2 for p in pos])
        nodos_ausentes = [p for p in lista_palabras if p not in G.nodes]
        colors = ['#E6E6FA' for _ in nodos_ausentes]
        R_v = [0.1*np.mod(ix,4)+R for ix in range(len(nodos_ausentes)) ]
        theta = [i*(2*np.pi/len(nodos_ausentes)) for i in range(len(nodos_ausentes))]
        pos_ausentes = [R_v[ix]*np.asarray([np.cos(t),np.sin(t)]) for ix,t in enumerate(theta)]
        pos_ausentes_dict = dict(zip(nodos_ausentes,pos_ausentes))
        A = nx.Graph()
        for n in nodos_ausentes:
            ix = lista_palabras.index(n)+1
            pd = str(round(100*matriz[0,ix],1))
            label = n+'\n'+pd
            A.add_node(n,label=label)
        nx.draw(A,pos_ausentes_dict,node_color=colors, with_labels = False)
        ausentes_labels = nx.get_node_attributes(A, 'label')
        nx.draw_networkx_labels(A, pos_ausentes_dict,labels=ausentes_labels, font_size=8, 
                                font_color='black')


    plt.title('Grafo Adireccional')
    plt.show()
    """
    return pos

def calcular_overlap_gll(data_train,data_test,data_sint):
    # Definir las PDFs
    p = lambda x: beta.pdf(x, data_train['Datos'][1], data_train['Datos'][2])
    q = lambda x: beta.pdf(x, data_test['Datos'][1], data_test['Datos'][2])
    r = lambda x: beta.pdf(x, data_sint['Datos'][1], data_sint['Datos'][2])

    # Función mínima entre las dos
    min_pdf = lambda x: np.minimum(p(x), q(x))
    # Calcular el overlap
    from scipy.integrate import quad
    overlap_test, _ = quad(min_pdf, 0, 1)
    # Función mínima entre las dos
    min_pdf = lambda x: np.minimum(p(x), r(x))
    # Calcular el overlap
    overlap_sint, _ = quad(min_pdf, 0, 1)
    return overlap_test,overlap_sint

def calcular_overlap_fll(alpha, beta_param,alpha_sint, beta_param_sint):
    # Definir las PDFs
    p = lambda x: beta.pdf(x, alpha, beta_param)
    q = lambda x: beta.pdf(x, alpha_sint, beta_param_sint)
    # Función mínima entre las dos
    min_pdf = lambda x: np.minimum(p(x), q(x))
    # Calcular el overlap
    from scipy.integrate import quad
    overlap, _ = quad(min_pdf, 0, 1)
    return overlap

def calcular_overlap_nnb(mu, sigma,mu_sint, sigma_sint):
    # Definir las PDFs
    p = lambda x: norm.pdf(x, mu, sigma)
    q = lambda x: norm.pdf(x, mu_sint, sigma_sint)
    # Función mínima entre las dos
    min_pdf = lambda x: np.minimum(p(x), q(x))
    # Calcular el overlap
    from scipy.integrate import quad
    overlap, _ = quad(min_pdf, -4, 10)
    return overlap
    
def calcular_R2_nnb(CN_mat,lista_palabras,listas_train,listas_sinteticas):
    # Calculo de R2:
    f,c=np.where(CN_mat==1)

    links=list()
    for a,b in zip(f,c):
        w1 = lista_palabras[a]
        w2 = lista_palabras[b]
        if (w2,w1) not in links:
            links.append((w1,w2))


    n_b_s = np.zeros(len(links))
    for l in listas_sinteticas:
        for ix,w1 in enumerate(l[0:-1]):
            w2 = l[ix+1]
            if (w1,w2) in links:
                jx = links.index((w1,w2))
                n_b_s[jx]+=1
            if (w2,w1) in links:
                jx = links.index((w2,w1))
                n_b_s[jx]+=1

    n_b_t = np.zeros(len(links))
    for l in listas_train:
        for ix,w1 in enumerate(l[0:-1]):
            w2 = l[ix+1]
            if (w1,w2) in links:
                jx = links.index((w1,w2))
                n_b_t[jx]+=1
            if (w2,w1) in links:
                jx = links.index((w2,w1))
                n_b_t[jx]+=1
                
    combinados = list(zip(n_b_t,links, n_b_s))
    combinados.sort(reverse=True)
    n_b_tsort,links_sort, n_b_ssort = zip(*combinados)
    from sklearn.metrics import r2_score
    r2 = r2_score(np.array(n_b_tsort)/len(listas_train),
                  np.array(n_b_ssort)/len(listas_sinteticas))
    return r2,n_b_tsort, n_b_ssort,links_sort

def guardar_datos_gll(model,data_train,data_test,data_sint,p_val_test,
                      overlap_test,p_val_sint,overlap_sint,archivo,fila):
    
    # Generamos la tabla para el excel
    header = ['Network', 'Data', 'Pr. jump','global likelihood' ,'p_value(train)','p_value(own)','alpha','beta','low 75','mode','high 75','Overlap']
    row_1 = [model,'Train','NA',data_train['Global'],1]+list(data_train['Datos'])+[1]
    row_2 = [model,'Test','NA',data_test['Global'],p_val_test]+list(data_test['Datos'])+[overlap_test]
    row_3 = [model,'Sinthetic','NA',data_sint['Global'],p_val_sint]+list(data_sint['Datos'])+[overlap_sint]
    df = pd.DataFrame([row_1,row_2,row_3],columns=header)
    # Guardamos en el excel
    
    # Parámetros
    hoja_destino = 'global_likelihood'
    inicio_fila = fila  # por ejemplo: fila 10
    inicio_columna = 1  # por ejemplo: columna E

    # Cargar el libro y la hoja
    wb = load_workbook(archivo)
    ws = wb[hoja_destino]

    # Escribir datos
    for i, fila in enumerate(df.values, start=inicio_fila ):
        for j, valor in enumerate(fila, start=inicio_columna):
            ws.cell(row=i, column=j, value=valor)

    # Guardar el archivo
    wb.save(archivo)
    
def guardar_datos_fll(alpha_sint, beta_param_sint,model,p_salto,p_value_sint,
                      p_value_sint_own,overlap,fila,archivo):
    aux = shortest_credible_interval(alpha_sint, beta_param_sint, alpha=0.75)
    header = ['Network', 'Pr. jump', 'p_value(train)','p_value(own)','alpha','beta','low 75','mode','high 75','Overlap']
    row_1 = [model,p_salto,p_value_sint,p_value_sint_own,alpha_sint,beta_param_sint,aux[0],beta_mode(alpha_sint, beta_param_sint),aux[1],overlap]
    df = pd.DataFrame([row_1],columns=header)

    # Guardamos el excel
    # Parámetros
    hoja_destino = 'frequency_likelihood'
    inicio_fila = fila  # por ejemplo: fila 10
    inicio_columna = 1  # por ejemplo: columna E

    # Cargar el libro y la hoja
    wb = load_workbook(archivo)
    ws = wb[hoja_destino]

    # Escribir datos
    for i, fila in enumerate(df.values, start=inicio_fila ):
        for j, valor in enumerate(fila, start=inicio_columna):
            ws.cell(row=i, column=j, value=valor)

    # Guardar el archivo
    wb.save(archivo)
    
def guardar_datos_nB(model,p_salto,p_value_sint,p_value_sint_own,
                     mu_sint,sigma_sint,overlap,r2,fila,archivo):
    header = ['Network', 'Pr. jump', 'p_value(train)','p_value(own)','mean','st. dev.','Overlap','R2']
    row_1 = [model,p_salto,p_value_sint,p_value_sint_own,mu_sint,sigma_sint,overlap,r2]
    df = pd.DataFrame([row_1],columns=header)
    
    # Guardamos el excel
    # Parámetros
    hoja_destino = 'normalized_bigrams'
    inicio_fila = fila  # por ejemplo: fila 10
    inicio_columna = 1  # por ejemplo: columna E

    # Cargar el libro y la hoja
    wb = load_workbook(archivo)
    ws = wb[hoja_destino]

    # Escribir datos
    for i, fila in enumerate(df.values, start=inicio_fila ):
        for j, valor in enumerate(fila, start=inicio_columna):
            ws.cell(row=i, column=j, value=valor)

    # Guardar el archivo
    wb.save(archivo)    


def calcular_media_geom_aparicion(listas_train,listas,lista_palabras):
    aparicion = calcular_aparicion(listas_train,lista_palabras)
    lengths = np.array([len(l) for l in listas])
    avg_lon = np.mean(lengths)
    l_nll = np.zeros(len(lengths))
    for ix,l in enumerate(listas):
        lon_l = len(l)
        probs = np.zeros(lon_l)
        for jx,w in enumerate(l):
            f1 = aparicion[lista_palabras.index(w)]
            probs[jx] = (1-(1-f1)**(lon_l/avg_lon))
        l_nll[ix] = np.sum(-np.log(probs))/lon_l
    probs_nll = np.exp(-l_nll)
    return probs_nll

def calcular_bigrams_relevantes(listas,lista_palabras,rel_mat):
    num_bigrams = np.zeros(len(listas))
    lon = np.zeros(len(listas))
    for jx,l in enumerate(listas):
        bigram_count=0
        lon[jx] = len(l)
        for ix,w1 in enumerate(l[0:-1]):
            w2 = l[ix+1]
            f = lista_palabras.index(w1)
            c = lista_palabras.index(w2)
            if rel_mat[f,c]==1:
                bigram_count+=1
        num_bigrams[jx]=bigram_count
    return num_bigrams

import random

def partir_en_5_aleatorio(lista):
    lista = lista[:]  # copia para no modificar la original
    random.shuffle(lista)  # desordena aleatoriamente
    
    n = len(lista)
    base, resto = divmod(n, 5)
    
    partes = []
    inicio = 0
    for i in range(5):
        tam = base + (1 if i < resto else 0)
        partes.append(lista[inicio:inicio+tam])
        inicio += tam
    
    complementarias = [ [elem for j, grupo in enumerate(partes) if j != i for elem in grupo]
                        for i in range(5) ]
    
    return partes, complementarias
    
def plot_with_interpolated_x(y_values,y_values_2, x_labels, n=10, m=10):
    """
    Grafica los puntos con posiciones X reescaladas tal que:
    - Los puntos etiquetados (primeros n + luego 1 de cada m) están homogéneamente espaciados.
    - Los puntos no etiquetados se sitúan interpolados entre las etiquetas,
      respetando su posición relativa real.
    
    Parámetros:
    - y_values: lista de valores en Y
    - x_labels: lista de etiquetas (misma longitud que y_values)
    - n: número de primeras etiquetas
    - m: frecuencia de etiquetas tras las primeras n
    """
    total = len(y_values)
    assert total == len(x_labels), "Las listas deben tener el mismo tamaño"

    x_real = np.arange(total)

    # Índices de los puntos etiquetados
    labeled_indices = list(range(n)) + list(range(n, total, m))
    labeled_indices = sorted(set(labeled_indices))

    # Posiciones homogéneas para etiquetas: 0, 1, 2, ...
    labeled_pos_uniform = np.arange(len(labeled_indices))

    # Crear array para nuevas posiciones x reescaladas
    x_rescaled = np.zeros(total, dtype=float)

    # Para cada segmento entre etiquetas consecutivas:
    for i in range(len(labeled_indices) - 1):
        start_idx = labeled_indices[i]
        end_idx = labeled_indices[i + 1]
        
        # Posiciones reales del segmento
        x_segment_real = x_real[start_idx:end_idx + 1]
        
        # Posiciones homogéneas del segmento
        x_segment_uniform = np.linspace(labeled_pos_uniform[i], labeled_pos_uniform[i+1], len(x_segment_real))
        
        # Asignar posiciones reescaladas para estos puntos
        x_rescaled[start_idx:end_idx + 1] = x_segment_uniform

    # Para los puntos antes del primer etiquetado (si existen)
    if labeled_indices[0] > 0:
        start_idx = 0
        end_idx = labeled_indices[0]
        x_segment_real = x_real[start_idx:end_idx + 1]
        x_segment_uniform = np.linspace(labeled_pos_uniform[0] - (end_idx - start_idx), labeled_pos_uniform[0], len(x_segment_real))
        x_rescaled[start_idx:end_idx + 1] = x_segment_uniform

    # Para los puntos después del último etiquetado (si existen)
    if labeled_indices[-1] < total - 1:
        start_idx = labeled_indices[-1]
        end_idx = total - 1
        x_segment_real = x_real[start_idx:end_idx + 1]
        x_segment_uniform = np.linspace(labeled_pos_uniform[-1], labeled_pos_uniform[-1] + (end_idx - start_idx), len(x_segment_real))
        x_rescaled[start_idx:end_idx + 1] = x_segment_uniform

    # Preparar etiquetas para ticks (solo en las posiciones etiquetadas)
    tick_positions = labeled_pos_uniform
    tick_labels = [x_labels[i] for i in labeled_indices]

    # Plot
    plt.figure(figsize=(14,12))
    plt.plot(x_rescaled, y_values, marker='o', markersize=4, linewidth=1)
    plt.plot(x_rescaled, y_values_2, marker='o', markersize=4, linewidth=1)
    plt.xticks(ticks=tick_positions, ha='right',labels=tick_labels, rotation=45, fontsize=14)
    plt.xlabel("BIGRAMS")
    plt.ylabel("COOCURRENCES (D=1)")
    plt.title("Coocurrences of relevant bigrams in training data and synthetic lists")
    plt.grid(True)
    plt.tight_layout()
    plt.show()