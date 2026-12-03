// Funciones de apoyo para calcular las métricas que pide el enunciado.

// Promedio de una lista de números (p. ej. la latencia media de las 20 consultas)
export const mean = (nums: number[]) =>
  nums.reduce((a, b) => a + b, 0) / nums.length;

// Similitud coseno entre dos vectores: 1 = mismo significado, 0 = sin relación
export function cosine(a: number[], b: number[]) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

// Métrica de diversidad: similitud coseno media entre los resultados de una búsqueda.
// Cuanto más baja, más distintos son los resultados entre sí.
export function avgPairwiseSimilarity(vectors: number[][]) {
  const sims: number[] = [];
  for (let i = 0; i < vectors.length; i++) {
    for (let j = i + 1; j < vectors.length; j++) {
      sims.push(cosine(vectors[i], vectors[j]));
    }
  }
  return mean(sims);
}

// Mide cuánto tarda fn: devuelve [resultado, milisegundos] (para la latencia)
export async function timed<T>(fn: () => Promise<T>): Promise<[T, number]> {
  const start = performance.now();
  const result = await fn();
  return [result, performance.now() - start];
}
