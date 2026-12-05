import { COLLECTION } from "../config/config.js";
import { QUERIES } from "../data/data.js";
import { embedTexts } from "../embeddings/embeddings.js";
import { mean, timed } from "../metrics/metrics.js";
import {
  client,
  createVectorStore,
  getStoredVectors,
} from "../vector-store/vector-store.js";
import { knnSearch } from "./knn.js";

// Búsqueda aproximada (ANN) con HNSW; hnswEf controla cuántos candidatos explora.
// LangChain no expone hnsw_ef, así que usamos el cliente de Qdrant.
async function hnswSearch(vector: number[], hnswEf: number, limit = 5) {
  const res = await client.query(COLLECTION, {
    query: vector,
    limit,
    params: { hnsw_ef: hnswEf },
    with_payload: true,
  });
  return res.points;
}

const BUILD_CONFIGS = [
  { m: 4, ef_construct: 16 },
  { m: 16, ef_construct: 100 },
  { m: 32, ef_construct: 200 },
];
const HNSW_EF_VALUES = [4, 16, 64, 128];

// Solo ejecuta el experimento si corriste ESTE archivo (no si otro lo importa)
if (import.meta.filename === process.argv[1]) {
  const queryVectors = await embedTexts(QUERIES); // fuera de la medición de latencia
  // Los vectores de los titulares ya están en Qdrant (los subió `npm run app`): los leemos de ahí
  const documentVectors = await getStoredVectors();

  console.log(
    `| m | ef_construct | hnsw_ef | Latencia media (ms) | Recall@5 | Latencia KNN (ms) |`,
  );
  console.log(`|---|---|---|---|---|---|`);

  for (const config of BUILD_CONFIGS) {
    // Recreamos la colección con la configuración HNSW (reutilizamos los mismos vectores)
    await createVectorStore(config, documentVectors);

    // Resultados exactos: referencia para el Recall@5 y latencia de KNN
    const exactIds: string[][] = [];
    const exactLatencies: number[] = [];
    for (const vector of queryVectors) {
      const [points, ms] = await timed(() => knnSearch(vector));
      exactIds.push(points.map((p) => String(p.id)));
      exactLatencies.push(ms);
    }

    for (const hnswEf of HNSW_EF_VALUES) {
      await hnswSearch(queryVectors[0], hnswEf); // calentamiento para no medir la latencia de la primera búsqueda que suele ser más lenta

      const latencies: number[] = [];
      const recalls: number[] = [];
      for (const [i, vector] of queryVectors.entries()) {
        const [points, ms] = await timed(() => hnswSearch(vector, hnswEf));
        latencies.push(ms);
        const found = points.filter((p) => exactIds[i].includes(String(p.id)));
        recalls.push(found.length / exactIds[i].length);
      }

      console.log(
        `| ${config.m} | ${config.ef_construct} | ${hnswEf} | ${mean(latencies).toFixed(2)} | ${mean(recalls).toFixed(3)} | ${mean(exactLatencies).toFixed(2)} |`,
      );
    }
  }
}
