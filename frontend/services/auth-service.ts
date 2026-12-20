import { apiRequest } from "@/lib/api-client";
import type { CurrentUserResponse, LoginResponse } from "@/types";

export interface RegisterPayload { name: string; email: string; password: string; }
export interface RegisterResponse { id: number; name: string; email: string; is_active: boolean; }

export const authService = {
  login: (email: string, password: string) => apiRequest<LoginResponse>("/api/auth_api/login", { method: "POST", body: JSON.stringify({ email, password }) }),
  register: (payload: RegisterPayload) => apiRequest<RegisterResponse>("/api/auth_api/register", { method: "POST", body: JSON.stringify(payload) }),
  me: (token: string) => apiRequest<CurrentUserResponse>("/api/auth_api/me", { headers: { Authorization: `Bearer ${token}` } }),
};

export const authSession = {
  getToken: () => typeof window === "undefined" ? null : sessionStorage.getItem("medshield_access_token"),
  saveToken: (token: string) => sessionStorage.setItem("medshield_access_token", token),
  clear: () => {
    sessionStorage.removeItem("medshield_access_token");
    sessionStorage.removeItem("medshield_last_audit");
  },
};
