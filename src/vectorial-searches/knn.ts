import { COLLECTION } from "../config/config.js";
import { QUERIES } from "../data/data.js";
import { embeddings } from "../embeddings/embeddings.js";
import { avgPairwiseSimilarity, mean, timed } from "../metrics/metrics.js";
import { client } from "../vector-store/vector-store.js";

// Búsqueda exacta (KNN): compara contra todos los vectores (exact: true).
export async function knnSearch(vector: number[], limit = 5) {
  const res = await client.query(COLLECTION, {
    query: vector,
    limit,
    params: { exact: true },
    with_payload: true,
    with_vector: true,
  });
  return res.points;
}

// Solo ejecuta el experimento si corriste ESTE archivo (no si otro lo importa)
if (import.meta.filename === process.argv[1]) {
  const queryVectors = await embeddings.embedDocuments(QUERIES); // fuera de la medición de latencia

  await knnSearch(queryVectors[0]); // calentamiento

  const latencies: number[] = [];
  const similarities: number[] = [];
  let example: Awaited<ReturnType<typeof knnSearch>> = [];

  for (const [i, vector] of queryVectors.entries()) {
    const [points, ms] = await timed(() => knnSearch(vector));
    latencies.push(ms);
    similarities.push(
      avgPairwiseSimilarity(points.map((p) => p.vector as number[])),
    );
    if (i === 0) example = points;
  }

  console.log(`\n🔎 KNN exacto: "${QUERIES[0]}"`);
  for (const p of example) {
    const metadata = p.payload?.metadata as { category: string };
    console.log(
      `  ${p.score.toFixed(3)} | ${metadata.category} | ${p.payload?.content}`,
    );
  }

  console.log(
    `\n| Método | Latencia media (ms) | Similitud media entre resultados |`,
  );
  console.log(`|---|---|---|`);
  console.log(
    `| KNN exacto | ${mean(latencies).toFixed(2)} | ${mean(similarities).toFixed(3)} |`,
  );
}
