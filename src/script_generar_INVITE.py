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
# el método INVITE
###################################################################
# Definición del optimizador:
class ASGDTransitionOptimizerFree:
    def __init__(self, lista_palabras,mascara,learning_rate=1,B_ini=None,coef = 10**-3):
        """
        Optimizer for transition matrix using ASGD.

        Args:
            lista_palabras: Lista de palabras ordenadas.
            learning_rate (float): Learning rate for the optimizer.
            B_ini: Matriz de parametros beta inicial
            coef: Coeficiente de regulación paara evitar overfitting
        """
        self.lista_palabras = lista_palabras
        self.learning_rate=learning_rate
        self.B_ini=B_ini
        # Si no se proporciona una B inicial se genera una aleatoria con 
        # números negativos grandes en la diagonal (para forzar ceros en la TPM)
        if B_ini is None:
            B_ini = torch.rand(len(lista_palabras)+1,len(lista_palabras)+1)
            B_ini -= 10**6*torch.eye(B_ini.shape[0])
        self.B = B_ini.clone().detach().requires_grad_(True)
        self.coef = coef
        self.mascara = torch.tensor(mascara)
        self.B2P()
        
    def B2P(self):
        # Convierte la matriz B en matriz P: Se construye con parámetros fijos que no 
        # se optimizan y parámetros móviles que SÍ se optimizan
        P_fija = torch.exp(self.B_ini)*(1-self.mascara-10**-8)
        P_movil = torch.exp(self.B)*(self.mascara+10**-8)
        target_sums = 1-P_fija.sum(dim=1,keepdim=True)
        row_sums = P_movil.sum(dim=1,keepdim=True)
        # Normalizar solo las filas con suma no nula
        non_zero_mask = row_sums != 0
        scaling_factors = torch.where(
            non_zero_mask,
            target_sums / row_sums,  # Factor para filas no nulas
            torch.zeros_like(row_sums)           # Factor cero para filas que suman 0
        )
        P_movil_norm = P_movil * scaling_factors
        self.P = P_fija + P_movil_norm
        
        # Crear una máscara con ceros en la diagonal
        mascara = 1 - torch.eye(self.B.size(0), device=self.B.device)
        self.B_nodiag = self.B * mascara
        
    def normalize(self):
        """Normalize rows of the transition matrix."""
        with torch.no_grad():
            
            # Si he especificado p_destino esa fila no se cambia:
            if self.p_destino is not None:
                self.T.data[0,1:]=self.p_destino
            # Si he especificado la probabilidad de salto. Esa columna no se cambia
            if self.p_salto is not None:
                # Tomamos la submatriz de pesos
                mat_pesos = self.T.data[1:,:][:,1:]
                # Calculamos la suma de las filas
                row_sums = mat_pesos.sum(dim=1, keepdim=True)
                # Paso 2: Crear una máscara para filas con suma no cero
                non_zero_mask = self.p_salto != 1
                # Normalizamos para que sumen 1-la p_salto de su fila
                mat_pesos_norm = mat_pesos * ((1-self.p_salto).view(-1, 1) / row_sums) * non_zero_mask   
                #Colocamos la nueva matriz de pesos en su sitio
                self.T.data[1:,:][:,1:]=mat_pesos_norm
                self.T.data[1:,0]=self.p_salto
            # En cualquier caso:
            self.T.data[self.restricciones[0],self.restricciones[1]] = 0
            self.T.data = torch.maximum(self.T, torch.tensor(1e-8))  # Avoid negative probabilities
            self.T.data /= self.T.sum(dim=1, keepdim=True)
    
    def log_likelihood(self, listas):
        """
        Compute the negative log-likelihood for a batch of sequences.

        Args:
            sequences (list of lists): Each sequence is a list of state indices.

        Returns:
            torch.Tensor: Negative log-likelihood for the sequences.
        """
        n_trans = sum([len(l) for l in listas])

        self.B2P()
        nll=0
        n_saltos = 1
        # Asegúrate de que las palabras y las matrices estén en tensores de PyTorch
        for lista in listas:
            # Convertimos los índices de las palabras a tensores de PyTorch
            indices = torch.tensor([0] + [self.lista_palabras.index(p) + 1 for p in lista], dtype=torch.long)
            
            # Convertimos la matriz de transición en un tensor de PyTorch
            matriz_lista = self.P[indices, :][:, indices]
            
            probs = torch.ones(len(lista), dtype=torch.float32)  # Creamos el tensor de probabilidades
            
            for n in range(len(lista)):  # n=0 sería la primera transición (de salto a la primera)
                # Formamos las matrices Q y R
                Q = matriz_lista[0:n+1, :][:, 0:n+1]
                R = matriz_lista[0:n+1, :][:, n+1:]
                
                try:
                    # Usamos torch.linalg.inv en lugar de np.linalg.inv
                    E = torch.linalg.inv(torch.eye(n+1, dtype=torch.float32) - Q)
                    # La multiplicación de matrices debe ser con tensores
                    probs[n] = torch.matmul(E[n, :], R[:, 0])
                except Exception as e:
                    probs[n] = 0  # En caso de un error, la probabilidad es 0 (evitar NaN o inf)

            
            nll -= torch.sum(torch.log(probs)) 
            
        return nll/n_trans + self.coef *torch.sum(self.B_nodiag**2)

    def step(self, sequences):
        """
        Perform one optimization step using ASGD.

        Args:
            sequences (list of lists): Batch of sequences to optimize on.
        """
        # Compute loss
        loss = self.log_likelihood(sequences)

        # Compute gradients
        loss.backward()

        # Update transition matrix
        with torch.no_grad():
            self.B.grad = self.B.grad * self.mascara
            self.B -= self.learning_rate * self.B.grad
            #self.T -= self.learning_rate * self.T.grad / optimizer.T.grad.norm()
            self.B.grad.zero_()
            
    def get_transition_matrix(self):
        """Return the current transition matrix."""
        return self.P.detach().numpy()
# Iniciamos el script:
# NOMBRES DE FICHEROS DE ENTRADA Y SALIDA
# Nombre de los ficheros de listas
nombre_archivo_train = 'ropa_train_supl.csv'
nombre_archivo_test = 'ropa_test_supl.csv'
# Nombre de los ficheros de salida:
nombre_fichero_palabras = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/lista_INVITE_001.txt'
nombre_fichero_TPM = 'G:/Mi unidad/02 - PROYECTOS/10 GraphGen/Data/Modelos/TPM_INVITE_001.txt'

# CARGAR DATOS
# # Cargamos las listas
listas_train = cg.cargar_lista_de_listas(nombre_archivo_train)
listas_test = cg.cargar_lista_de_listas(nombre_archivo_test)
listas_adaptadas,t,o = cg.adaptar_nuevas_listas(listas_train,listas_test)
lista_palabras = cg.lista_palabras_unicas(listas_train)

# Inicializamos la matriz de transiciones de forma aleatoria
matriz_pesos = np.random.rand(len(lista_palabras),len(lista_palabras))
np.fill_diagonal(matriz_pesos, 0)
destino_salto = np.random.rand(len(lista_palabras))
# Inicializamos la probabilidad de salto en 0 porque el metodo INVITE no contempla el salto
p_salto_v = 0*np.ones(len(lista_palabras))
# Calculamos la matriz de salto
mat_trans_salto=cg.construir_matriz_transicion(p_salto_v,destino_salto,matriz_pesos)
# Cambiamos ceros para evitar logaritmo de 0
ceros = np.where(mat_trans_salto == 0)
mat_trans_salto[ceros] = 10**-8
# Generamos la matriz de parámetros beta
beta = torch.tensor(np.log(mat_trans_salto))
# Realizamos mascara:
mascara = np.ones(mat_trans_salto.shape)
# Ponemos a 0 (no optimizable) la primera columna (mantenemos en 0 la probabilidad de salto)
mascara[:,0]=0
# Seleccionamos el coeficiente para evitar overfitting:
coef = 10**-5
# Configuramos el optimizador
optimizer = ASGDTransitionOptimizerFree(lista_palabras,mascara,B_ini=beta,learning_rate=200,coef = coef)
# Ajustamos el máximo de épocas
max_epochs = 200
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
max_epochs = 200
optimizer.learning_rate = 100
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
max_epochs = 100 
optimizer.learning_rate = 10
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
