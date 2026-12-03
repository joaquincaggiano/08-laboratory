# Laboratorio 08: búsqueda vectorial con Qdrant

Comparación de tres técnicas de búsqueda vectorial sobre 1.000 titulares de noticias (dataset *Colombian Spanish News*):

- **KNN**: búsqueda exacta (`exact: true`).
- **ANN con HNSW**: búsqueda aproximada, probando distintos valores de `m`, `ef_construct` y `hnsw_ef`.
- **MMR**: diversificación de resultados (5 resultados de entre 50 candidatos, con `diversity` 0, 0.5 y 1).

Hecho con TypeScript, LangChain y Qdrant.

## Requisitos

- Node.js 22 o superior
- Docker
- Python 3 (solo para descargar el dataset)
- Acceso al modelo de embeddings `embed` de la academia

## Instalación

### 1. Levantar Qdrant

```bash
docker run -d --name qdrant-avanzado -p 127.0.0.1:6333:6333 -v qdrant_avanzado_storage:/qdrant/storage qdrant/qdrant
```

Dashboard: <http://localhost:6333/dashboard>

Si el contenedor ya existe pero está detenido: `docker start qdrant-avanzado`.

### 2. Instalar dependencias

```bash
npm install
```

### 3. Configurar variables de entorno

Crea un archivo `.env` en la raíz del proyecto con estas variables:

```env
OPENAI_API_KEY=...
OPENAI_BASE_URL=...
MODEL=embed
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION_NAME=news
```

`MODEL`, `QDRANT_URL` y `QDRANT_COLLECTION_NAME` son opcionales. Si no existen, se usan los valores de arriba.

> El `.env` está en el `.gitignore`. No lo incluyas en el `.zip`.

### 4. Descargar el dataset

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install datasets
python descargar.py
```

Esto genera `documentos.json` con 1.000 titulares y sus categorías. No se incluye en el `.zip`.

## Ejecución

Ejecuta los scripts en este orden:

```bash
npm run app     # 1. genera los embeddings y carga los titulares en Qdrant
npm run knn     # 2. búsqueda exacta: latencia y diversidad
npm run mmr     # 3. sin MMR vs MMR con diversity 0, 0.5 y 1
npm run hnsw    # 4. configuraciones de HNSW: latencia y Recall@5
```

Cada script imprime en consola los resultados y una tabla en Markdown.

> `npm run hnsw` recrea la colección varias veces y la deja con la última configuración (`m=32`). Si después quieres volver a ejecutar `knn` o `mmr` con la configuración estándar, ejecuta `npm run app` otra vez.

## Estructura

```
src/
  app.ts                       # ingesta: embeddings + carga en Qdrant
  config/config.ts             # variables de entorno y constantes
  data/data.ts                 # documentos (documentos.json) y las 20 consultas
  embeddings/embeddings.ts     # modelo de embeddings (OpenAIEmbeddings)
  vector-store/vector-store.ts # cliente de Qdrant y creación de la colección
  metrics/metrics.ts           # latencia, similitud coseno y diversidad
  vectorial-searches/
    knn.ts                     # búsqueda exacta
    hnsw.ts                    # búsqueda aproximada (HNSW)
    mmr.ts                     # búsqueda con MMR
descargar.py                   # descarga el dataset
```

## Métricas

| Métrica | Qué mide |
|---|---|
| Latencia media | Milisegundos por búsqueda, promedio de 20 consultas (sin contar la generación de embeddings, salvo en `mmr`) |
| Recall@5 | Proporción de los 5 resultados de KNN que HNSW también recupera |
| Similitud media entre resultados | Similitud coseno media entre los 5 resultados. Cuanto más baja, más diversos son |

## Notas

- LangChain no expone `exact` ni `hnsw_ef`, así que `knn.ts` y `hnsw.ts` consultan Qdrant con su cliente directamente.
- En `mmr.ts` se usa `maxMarginalRelevanceSearch` de LangChain. El vector store de Qdrant envía `lambda` como `diversity` y `fetchK` como `candidates_limit` al MMR nativo de Qdrant.
- En `mmr.ts` la latencia incluye generar el embedding de la consulta, porque LangChain lo hace dentro de la búsqueda. Afecta igual a todas las variantes.
- Los embeddings de los titulares se generan una sola vez por script y se reutilizan (por ejemplo, entre las configuraciones de `hnsw.ts`).
