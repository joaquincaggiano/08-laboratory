import { OpenAIEmbeddings } from "@langchain/openai";
import { EMBED_MODEL } from "../config/config.js";
import { documents } from "../data/data.js";

const BATCH_SIZE = 10; // textos por petición (lotes chicos para no superar el rate limit)
const PAUSE_MS = 1000; // pausa entre lotes
const MAX_ATTEMPTS = 8;
const BASE_DELAY_MS = 2000;
const MAX_DELAY_MS = 30_000;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// Reintenta con backoff exponencial y "full jitter":
// espera un tiempo al azar entre 0 y min(MAX, BASE * 2^intento)
async function withRetries<T>(fn: () => Promise<T>): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await fn();
    } catch (error) {
      if (attempt >= MAX_ATTEMPTS) throw error;
      const ceiling = Math.min(
        MAX_DELAY_MS,
        BASE_DELAY_MS * 2 ** (attempt - 1),
      );
      const wait = Math.random() * ceiling;
      console.log(
        `  Rate limit, reintento ${attempt}/${MAX_ATTEMPTS - 1} en ${(wait / 1000).toFixed(1)}s`,
      );
      await sleep(wait);
    }
  }
}

// Cada llamada al modelo (también las que hace LangChain por dentro) se reintenta
class RetryingEmbeddings extends OpenAIEmbeddings {
  override embedDocuments(texts: string[]) {
    return withRetries(() => super.embedDocuments(texts));
  }
  override embedQuery(text: string) {
    return withRetries(() => super.embedQuery(text));
  }
}

export const embeddings = new RetryingEmbeddings({
  model: EMBED_MODEL,
  batchSize: BATCH_SIZE,
  maxConcurrency: 1, // una petición a la vez
  maxRetries: 0, // los reintentos los hacemos nosotros (con jitter)
});

// Convierte una lista de textos en vectores, de a lotes y con pausa entre ellos
export async function embedTexts(texts: string[]) {
  const vectors: number[][] = [];
  for (let i = 0; i < texts.length; i += BATCH_SIZE) {
    vectors.push(
      ...(await embeddings.embedDocuments(texts.slice(i, i + BATCH_SIZE))),
    );
    if (texts.length > BATCH_SIZE) {
      console.log(
        `  Embeddings: ${Math.min(i + BATCH_SIZE, texts.length)}/${texts.length}`,
      );
    }
    await sleep(PAUSE_MS);
  }
  return vectors;
}

// Embeddings de los 1.000 titulares (se generan una sola vez por ejecución)
export function embedDocuments() {
  return embedTexts(documents.map((d) => d.pageContent));
}
