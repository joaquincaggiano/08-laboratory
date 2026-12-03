import fs from "node:fs";
import path from "node:path";
import { Document } from "@langchain/core/documents";
import { ROOT } from "../config/config.js";

// documentos.json lo genera descargar.py con las claves "texto" y "categoria"
export const documents: Document[] = JSON.parse(
  fs.readFileSync(path.join(ROOT, "documentos.json"), "utf-8"),
).map(
  (document: { id: number; texto: string; categoria: string }) =>
    new Document({
      pageContent: document.texto,
      metadata: { id: document.id, category: document.categoria },
    }),
);

// 20 consultas para los experimentos
export const QUERIES = [
  "elecciones presidenciales en Colombia",
  "reforma tributaria y economía del país",
  "partido de la selección Colombia de fútbol",
  "violencia y conflicto armado en las regiones",
  "acuerdo de paz con grupos guerrilleros",
  "precio del dólar y la inflación",
  "lluvias, inundaciones y emergencias climáticas",
  "sistema de salud y hospitales",
  "narcotráfico y cultivos ilícitos",
  "corrupción en entidades del Estado",
  "educación y universidades públicas",
  "Bogotá movilidad y transporte público",
  "festival de música y cultura colombiana",
  "relaciones con Venezuela y la frontera",
  "ciclismo y deportistas colombianos",
  "precio del petróleo y la minería",
  "protestas y paro nacional",
  "turismo en Cartagena y el Caribe",
  "pandemia y vacunación contra el covid",
  "justicia, fiscalía y juicios a políticos",
];
