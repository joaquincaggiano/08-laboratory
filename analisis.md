# Análisis

## ¿Qué diferencias existen entre KNN y ANN?

La diferencia es que KNN compara la consulta con todos los vectores y siempre devuelve el resultado exacto, pero su costo aumenta con el tamaño de la colección, ya que tiene que revisar todos los vectores. 

En cambio ANN genera un grafo para recorrer solo una parte de los vectores (los vecinos dados por el parámetro `m`): es más rápido, aunque puede dejar fuera algún vecino real. En nuestros resultados HNSW tardó entre 1.2 y 1.4 ms frente a unos 5 ms de KNN, con un Recall@5 de entre 0.61 y 1.00 según la configuración.

## ¿Cómo afectan los parámetros de HNSW a la velocidad, precisión y consumo de memoria?

El parámetro `hnsw_ef` (candidatos que explora cada búsqueda) fue lo que más cambió la precisión: con 4 el recall estuvo entre 0.61 y 0.85, y con 64 o más llegó a 0.98–1.00, casi sin cambiar la latencia. 

El parámetro `m` (conexiones por nodo) mejora el recall cuando `hnsw_ef` es bajo, pero un grafo más conectado ocupa más memoria, y `ef_construct` alto hace más lenta la construcción del índice.

## ¿Por qué los resultados más similares no siempre son los más útiles?

Porque en relación a una pregunta como "elecciones presidenciales en Colombia", que es muy amplia o que pueda abarcar muchos temas, tener los resultados con mayor similitud siempre hablarán de lo mismo, por lo que justamente en este tipo de consultas, jugar un poco con el parámetro `diversity` puede darnos  información variada que ayude a completar la respuesta. Hay que tener en cuenta que un `diversity` de 1 puede traernos titulares poco relacionados con la consulta.

## ¿En qué situaciones utilizarías MMR en un sistema RAG?

Lo utilizaría para preguntas amplias que no puedan responderse de manera específica. Donde nos conviene tener una variedad de vectores obtenidos para que la respuesta sea más completa y no solo recuperemos vectores que hablen de lo mismo y sea repetitivo.
