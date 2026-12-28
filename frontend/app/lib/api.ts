export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function responseError(response: Response): Promise<ApiError> {
  const payload = await response.json().catch(() => null);
  const detail = typeof payload?.detail === "string" ? payload.detail : null;
  return new ApiError(detail || `API request failed (${response.status}).`, response.status);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) throw await responseError(response);
  return response.json() as Promise<T>;
}

export const api = {
  get<T>(path: string): Promise<T> {
    return requestJson<T>(path);
  },

  upload<T>(path: string, file: File): Promise<T> {
    const body = new FormData();
    body.append("file", file);
    return requestJson<T>(path, { method: "POST", body });
  },
};

export function userFacingApiError(error: unknown, fallback: string): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error && error.message === "Failed to fetch") {
    return "Could not connect to the FaceShield API. Start the backend and try again.";
  }
  return error instanceof Error ? error.message : fallback;
}
