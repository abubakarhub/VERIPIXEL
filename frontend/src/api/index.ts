export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal, cache: "no-store" });
  return parseJson<T>(response);
}

export async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const info = await response.json().catch(() => null);
    throw new Error(typeof info?.detail === "string" ? info.detail : `Request failed (${response.status}).`);
  }
  return response.json() as Promise<T>;
}
