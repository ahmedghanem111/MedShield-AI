export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = "ApiError";
  }
}

export async function apiRequest<T>(path: string, init: RequestInit = {}, expectedStatus?: number): Promise<T> {
  const headers = new Headers(init.headers);
  // FormData must be sent without Content-Type so fetch can add its boundary.
  if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(path, { ...init, headers, cache: "no-store" });
  } catch {
    throw new ApiError("Unable to reach the MedShield API. Check your connection and try again.", 0);
  }

  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null);
    const detail = typeof body === "object" && body !== null && "detail" in body
      ? (body as { detail?: unknown }).detail
      : null;
    const validationMessages = Array.isArray(detail)
      ? detail.map((item) => {
          if (typeof item === "string") return item;
          if (typeof item === "object" && item !== null && "msg" in item) return String((item as { msg: unknown }).msg);
          return "";
        }).filter(Boolean).join(" ")
      : "";
    const message = typeof detail === "string" ? detail : validationMessages || `Request failed with status ${response.status}.`;
    if (response.status === 401 && headers.has("Authorization") && typeof window !== "undefined") {
      sessionStorage.removeItem("medshield_access_token");
      window.location.assign("/login?expired=1");
    }
    throw new ApiError(message, response.status);
  }

  if (expectedStatus !== undefined && response.status !== expectedStatus) {
    throw new ApiError(`Unexpected success status ${response.status}; expected ${expectedStatus}.`, response.status);
  }

  return response.json() as Promise<T>;
}
