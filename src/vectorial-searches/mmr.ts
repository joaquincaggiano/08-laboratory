import type { Document } from "@langchain/core/documents";
import { QUERIES } from "../data/data.js";
import { COLLECTION } from "../config/config.js";
import { avgPairwiseSimilarity, mean, timed } from "../metrics/metrics.js";
import { client, getVectorStore } from "../vector-store/vector-store.js";

const K = 5;
const FETCH_K = 50; // candidatos entre los que MMR elige
const DIVERSITY_VALUES = [0, 0.5, 1];

// Solo ejecuta el experimento si corriste ESTE archivo (no si otro lo importa)
if (import.meta.filename === process.argv[1]) {
  const vectorStore = await getVectorStore();

  // En el vector store de Qdrant, `lambda` se envía como `diversity` a Qdrant
  const variants: {
    name: string;
    search: (query: string) => Promise<Document[]>;
  }[] = [
    {
      name: "Sin MMR",
      search: (query) => vectorStore.similaritySearch(query, K),
    },
    ...DIVERSITY_VALUES.map((diversity) => ({
      name: `MMR diversity=${diversity}`,
      search: (query: string) =>
        vectorStore.maxMarginalRelevanceSearch(query, {
          k: K,
          fetchK: FETCH_K,
          lambda: diversity,
        }),
    })),
  ];

  const rows: string[] = [];

  for (const { name, search } of variants) {
    await search(QUERIES[0]); // calentamiento

    const latencies: number[] = [];
    const similarities: number[] = [];
    let example: Document[] = [];

    for (const [i, query] of QUERIES.entries()) {
      const [docs, ms] = await timed(() => search(query));
      latencies.push(ms);

      // LangChain devuelve documentos sin vectores: se los pedimos a Qdrant por id
      const points = await client.retrieve(COLLECTION, {
        ids: docs.map((d) => d.id as string),
        with_vector: true,
      });
      const vectors = points.map((p) => p.vector as number[]);
      similarities.push(avgPairwiseSimilarity(vectors));

      if (i === 0) example = docs;
    }

    // Resultados de la primera consulta (útil para las capturas)
    console.log(`\n🔎 ${name}: "${QUERIES[0]}"`);
    for (const doc of example) {
      console.log(`  ${doc.metadata.category} | ${doc.pageContent}`);
    }

    rows.push(
      `| ${name} | ${mean(latencies).toFixed(2)} | ${mean(similarities).toFixed(3)} |`,
    );
  }

  console.log(
    `\n| Variante | Latencia media (ms) | Similitud media entre resultados |`,
  );
  console.log(`|---|---|---|`);
  rows.forEach((r) => console.log(r));
}
