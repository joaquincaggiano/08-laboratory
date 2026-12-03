import { COLLECTION } from "./config/config.js";
import { client, createVectorStore } from "./vector-store/vector-store.js";

// Ingesta: genera los embeddings de los titulares y llena Qdrant
await createVectorStore();

const info = await client.getCollection(COLLECTION);
console.log(`Documentos en Qdrant: ${info.points_count}`);
