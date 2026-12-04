# Resultados: KNN, HNSW y MMR con Qdrant

## Configuración del experimento

| Parámetro               | Valor                                                                                                                                    |
| :---------------------- | :--------------------------------------------------------------------------------------------------------------------------------------- |
| Dataset                 | 1.000 titulares de *Colombian Spanish News*                                                                                              |
| Modelo de embeddings    | `embed` (1.024 dimensiones)                                                                                                              |
| Distancia               | Coseno                                                                                                                                   |
| Consultas               | 20 (las mismas en todos los experimentos)                                                                                                |
| Resultados por búsqueda | 5                                                                                                                                        |
| Qdrant                  | Docker local, con `indexing_threshold = 1` y `full_scan_threshold = 10` (KB) para que se construya y use el índice HNSW con este volumen |

Las latencias son la media de las 20 consultas. En KNN y HNSW no incluyen la generación del embedding de la consulta. En MMR sí la incluyen (ver notas).

---

## 1. Búsqueda exacta (KNN)

Búsqueda exhaustiva con `exact: true`.

| Método     | Latencia media (ms) | Similitud media entre resultados |
| :--------- | ------------------: | -------------------------------: |
| KNN exacto |                3.95 |                            0.564 |

Los 5 vecinos más cercanos de la consulta `"elecciones presidenciales en Colombia"`:

|  #  | Score | Categoría     | Titular                                                                            |
| :-: | ----: | :------------ | :--------------------------------------------------------------------------------- |
|  1  | 0.603 | macroeconomia | Relevante \| Fitch no ve que Colombia recupere grado de inversión en corto plazo   |
|  2  | 0.601 | innovación    | Incertidumbre por elecciones en Colombia en mayoría de empresarios con inversiones |
|  3  | 0.599 | macroeconomia | Colombia perdió cuatro años de crecimiento económico en 2020                       |
|  4  | 0.593 | alianzas      | Atención \| Vacunación contra Covid-19 inicia el 20 de febrero en Colombia         |
|  5  | 0.593 | macroeconomia | Desempleo en Colombia: ¿por qué no baja como se espera?                            |

---

## 2. Búsqueda aproximada (HNSW)

Se probaron 3 configuraciones de construcción (`m`, `ef_construct`) y 4 valores de `hnsw_ef` en cada una. El Recall@5 compara los 5 resultados de HNSW con los 5 de KNN.

|   m | ef_construct | hnsw_ef | Latencia media (ms) | Recall@5 | Latencia KNN (ms) |
| --: | -----------: | ------: | ------------------: | -------: | ----------------: |
|   4 |           16 |       4 |                1.31 |    0.610 |              5.26 |
|   4 |           16 |      16 |                1.42 |    0.840 |              5.26 |
|   4 |           16 |      64 |                1.25 |    0.980 |              5.26 |
|   4 |           16 |     128 |                1.23 |    1.000 |              5.26 |
|  16 |          100 |       4 |                1.22 |    0.820 |              5.11 |
|  16 |          100 |      16 |                1.29 |    0.980 |              5.11 |
|  16 |          100 |      64 |                1.42 |    1.000 |              5.11 |
|  16 |          100 |     128 |                1.22 |    1.000 |              5.11 |
|  32 |          200 |       4 |                1.24 |    0.850 |              4.90 |
|  32 |          200 |      16 |                1.25 |    0.970 |              4.90 |
|  32 |          200 |      64 |                1.36 |    1.000 |              4.90 |
|  32 |          200 |     128 |                1.27 |    1.000 |              4.90 |

### Qué se observa

- **Velocidad:** HNSW tarda entre 1.2 y 1.4 ms por búsqueda, frente a unos 5 ms de KNN en la misma ejecución. Es unas 4 veces más rápido.
- **Latencia y `hnsw_ef`:** no se ve una tendencia clara. Las diferencias entre filas son de décimas de milisegundo, dentro del ruido de la medición. Con solo 1.000 vectores, explorar más candidatos casi no cuesta tiempo.
- **Precisión y `hnsw_ef`:** es lo que más cambia el resultado. Con `hnsw_ef = 4` el recall va de 0.61 a 0.85, con 16 sube a 0.84–0.98, y con 64 o más llega a 0.98–1.00.
- **Precisión y `m`:** con `hnsw_ef = 4`, aumentar `m` mejora el recall (0.610 con `m=4`, 0.820 con `m=16`, 0.850 con `m=32`). Con `hnsw_ef` altos las tres configuraciones llegan a 1.000, así que la diferencia desaparece.
- **Latencia de KNN:** varía entre 4.90 y 5.26 ms según la ejecución, y en `npm run knn` fue 3.95 ms. KNN no usa el índice, así que esa diferencia es variación de la medición y no un efecto de `m` o `ef_construct`.

---

## 3. Búsqueda MMR

MMR con 50 candidatos y 5 resultados, usando `maxMarginalRelevanceSearch` de LangChain (`lambda` se envía como `diversity` a Qdrant). Como referencia, la búsqueda normal sin MMR.

| Variante          | Latencia media (ms) | Similitud media entre resultados |
| :---------------- | ------------------: | -------------------------------: |
| Sin MMR           |              275.26 |                            0.564 |
| MMR diversity=0   |              172.98 |                            0.564 |
| MMR diversity=0.5 |              168.49 |                            0.529 |
| MMR diversity=1   |              543.49 |                            0.521 |

La similitud media es el coseno medio entre los 5 resultados: cuanto más baja, más diversos son entre sí.

### Búsquedas con y sin MMR

Resultados de la consulta `"elecciones presidenciales en Colombia"`.

**Sin MMR** (con `diversity=0` se obtienen exactamente los mismos 5 resultados, en el mismo orden)

|  #  | Categoría     | Titular                                                                            |
| :-: | :------------ | :--------------------------------------------------------------------------------- |
|  1  | macroeconomia | Relevante \| Fitch no ve que Colombia recupere grado de inversión en corto plazo   |
|  2  | innovación    | Incertidumbre por elecciones en Colombia en mayoría de empresarios con inversiones |
|  3  | macroeconomia | Colombia perdió cuatro años de crecimiento económico en 2020                       |
|  4  | alianzas      | Atención \| Vacunación contra Covid-19 inicia el 20 de febrero en Colombia         |
|  5  | macroeconomia | Desempleo en Colombia: ¿por qué no baja como se espera?                            |

**MMR con `diversity=0.5`**

|  #  | Categoría     | Titular                                                                                      |
| :-: | :------------ | :------------------------------------------------------------------------------------------- |
|  1  | macroeconomia | Relevante \| Fitch no ve que Colombia recupere grado de inversión en corto plazo             |
|  2  | alianzas      | Atención \| Vacunación contra Covid-19 inicia el 20 de febrero en Colombia                   |
|  3  | regulaciones  | Por fin, la ley de prevención del desperdicio alimentario                                    |
|  4  | reputacion    | SuperApp Rappi es el nuevo patrocinador de la Confederación Brasileña de Fútbol              |
|  5  | reputacion    | Rappi Colombia: las regiones que más consumen café son Bogotá, Atlántico, Boyacá y Antioquia |

**MMR con `diversity=1`**

|  #  | Categoría     | Titular                                                                                                                  |
| :-: | :------------ | :----------------------------------------------------------------------------------------------------------------------- |
|  1  | macroeconomia | Relevante \| Fitch no ve que Colombia recupere grado de inversión en corto plazo                                         |
|  2  | regulaciones  | Por fin, la ley de prevención del desperdicio alimentario                                                                |
|  3  | macroeconomia | Inflación: ¿cómo afecta la guerra Rusia-Ucrania a Latinoamérica?                                                         |
|  4  | innovación    | Noticias positivas de Nequi, CocaCola Femsa y Scott                                                                      |
|  5  | alianzas      | “Dios libre a Colombia de una dictadura socialista radical”: John Milton Rodríguez anuncia su voto por Rodolfo Hernández |

Las capturas originales de la terminal están en la carpeta `imgs/` (`knn-call.png`, `hnsw-call.png` y `mmr-call.png`).

### Qué se observa

- **`diversity=0` equivale a no usar MMR:** devuelve los mismos 5 titulares en el mismo orden y la misma similitud media (0.564).
- **Más diversidad, menos similitud entre resultados:** baja de 0.564 a 0.529 con `diversity=0.5` y a 0.521 con `diversity=1`.
- **Los resultados cambian de tema:** sin MMR, los 5 titulares hablan de Colombia, economía y elecciones. Con `diversity=0.5` aparecen titulares como *"Por fin, la ley de prevención del desperdicio alimentario"* y *"SuperApp Rappi es el nuevo patrocinador de la Confederación Brasileña de Fútbol"*. Con `diversity=1` se mezclan economía, regulación, innovación y política, pero se pierde relevancia respecto a la consulta.
- **Latencia:** los valores (de 168 a 543 ms) no son comparables con los de KNN y HNSW. En MMR, LangChain genera el embedding de la consulta dentro de cada búsqueda, y esa llamada de red domina el tiempo. La variación entre variantes (por ejemplo 543 ms con `diversity=1` frente a 168 ms con `diversity=0.5`) se parece más a variación de la red que a un coste real de MMR, aunque con estos datos no se puede asegurar.

---

## Resumen comparativo

| Método                                    |        Latencia media (ms) |                 Recall@5 | Similitud media entre resultados |
| :---------------------------------------- | -------------------------: | -----------------------: | -------------------------------: |
| KNN exacto                                |                       3.95 | 1.000 (es la referencia) |                            0.564 |
| HNSW (m=16, ef_construct=100, hnsw_ef=64) |                       1.42 |                    1.000 |                        no medida |
| HNSW (m=16, ef_construct=100, hnsw_ef=4)  |                       1.22 |                    0.820 |                        no medida |
| Sin MMR                                   | 275.26 (incluye embedding) |                      n/a |                            0.564 |
| MMR diversity=0.5                         | 168.49 (incluye embedding) |                      n/a |                            0.529 |
| MMR diversity=1                           | 543.49 (incluye embedding) |                      n/a |                            0.521 |
