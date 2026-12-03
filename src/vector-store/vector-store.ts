import { QdrantVectorStore } from "@langchain/qdrant";
import { QdrantClient } from "@qdrant/js-client-rest";
import { COLLECTION, QDRANT_URL } from "../config/config.js";
import { documents } from "../data/data.js";
import { embedDocuments, embeddings } from "../embeddings/embeddings.js";

// Cliente de Qdrant para lo que LangChain no expone (exact, hnsw_ef)
export const client = new QdrantClient({ url: QDRANT_URL });

type HnswConfig = {
  m?: number;
  ef_construct?: number;
  full_scan_threshold?: number; // KB: por debajo de esto Qdrant hace búsqueda completa
  indexing_threshold?: number; // KB: con 1000 vectores obliga a construir el índice
};

// Conecta con la colección existente
export function getVectorStore() {
  return QdrantVectorStore.fromExistingCollection(embeddings, {
    client,
    collectionName: COLLECTION,
  });
}

// Recrea la colección (coseno + config HNSW) y sube los documentos.
// Si ya tienes los vectores, pásalos para no volver a generarlos.
export async function createVectorStore(
  {
    m = 16,
    ef_construct = 100,
    full_scan_threshold = 10,
    indexing_threshold = 1,
  }: HnswConfig = {},
  vectors?: number[][],
) {
  vectors ??= await embedDocuments();

  await client.deleteCollection(COLLECTION).catch(() => {});

  const vectorStore = new QdrantVectorStore(embeddings, {
    client,
    collectionName: COLLECTION,
    collectionConfig: {
      vectors: {
        size: vectors[0].length,
        distance: "Cosine",
      },
      hnsw_config: {
        m,
        ef_construct,
        full_scan_threshold,
      },
      optimizers_config: { indexing_threshold },
    },
  });

  await vectorStore.addVectors(vectors, documents);
  await waitForIndex();
  return vectorStore;
}

// Espera a que Qdrant termine de construir el índice HNSW
async function waitForIndex(timeoutMs = 60_000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const info = await client.getCollection(COLLECTION);
    if (
      info.status === "green" &&
      (info.indexed_vectors_count ?? 0) >= (info.points_count ?? 0)
    ) {
      return;
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  console.log("Aviso: el índice no terminó de construirse a tiempo");
}
