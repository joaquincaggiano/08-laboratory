import "dotenv/config";
import path from "node:path";

export const EMBED_MODEL = process.env.MODEL || "embed";
export const QDRANT_URL = process.env.QDRANT_URL || "http://localhost:6333";
export const COLLECTION = process.env.QDRANT_COLLECTION_NAME || "news";

// Raíz del proyecto (src/ está un nivel por debajo)
export const ROOT = path.join(import.meta.dirname, "..", "..");
