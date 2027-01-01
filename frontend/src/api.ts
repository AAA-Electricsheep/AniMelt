export interface EdgeSettings {
  erode_px: number;
  decontaminate: boolean;
  remove_islands: boolean;
}

export interface Cutout {
  id: string;
  name: string;
  width: number;
  height: number;
  cutout_version: number;
  undo_count: number;
  settings: EdgeSettings;
}

let apiBase = "";

export async function initApiBase() {
  if ("__TAURI_INTERNALS__" in window && !apiBase) {
    const { invoke } = await import("@tauri-apps/api/core");
    apiBase = await invoke<string>("get_backend_url");
  }
}

async function request(url: string, init?: RequestInit) {
  const headers = new Headers(init?.headers);
  if (init?.method === "POST") headers.set("X-AniMelt", "cutout");
  const response = await fetch(apiBase + url, { ...init, headers });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `请求失败（${response.status}）`);
  }
  return response;
}

async function post<T>(url: string, body?: object): Promise<T> {
  const response = await request(url, {
    method: "POST",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  return response.json();
}

const cutoutUrl = (id: string) => `/api/cutout/${id}`;

export const api = {
  async importImage(file: File): Promise<Cutout> {
    await initApiBase();
    const form = new FormData();
    form.append("file", file);
    return (await request("/api/cutout", { method: "POST", body: form })).json();
  },
  imageUrl: ({ id, cutout_version }: Cutout) => `${apiBase}${cutoutUrl(id)}/image?v=${cutout_version}`,
  async exportImage(id: string) {
    return (await request(`${cutoutUrl(id)}/image`)).blob();
  },
  edges: (id: string, settings: EdgeSettings) => post<Cutout>(`${cutoutUrl(id)}/edges`, settings),
  undo: (id: string) => post<Cutout>(`${cutoutUrl(id)}/undo`),
  magicWand: (id: string, u: number, v: number, tolerance: number) =>
    post<{ state: Cutout; removed_pixels: number }>(`${cutoutUrl(id)}/wand`, { u, v, tolerance }),
  applyMattingBrush: (
    id: string,
    points: Array<{ u: number; v: number }>,
    radius_norm: number,
    mode: "erase" | "restore",
  ) => post<{ state: Cutout }>(`${cutoutUrl(id)}/brush`, { points, radius_norm, mode }),
};
