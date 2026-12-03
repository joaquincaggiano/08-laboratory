import { OpenAIEmbeddings } from "@langchain/openai";
import { EMBED_MODEL } from "../config/config.js";
import { documents } from "../data/data.js";

export const embeddings = new OpenAIEmbeddings({
  model: EMBED_MODEL,
  batchSize: 50, // textos por petición (lotes pequeños para no superar el rate limit)
  maxConcurrency: 1, // una petición a la vez
  maxRetries: 6,
});

// Embeddings de los 1.000 titulares (se generan una sola vez por ejecución)
export function embedDocuments() {
  return embeddings.embedDocuments(documents.map((d) => d.pageContent));
}
