import { apiRequest } from "@/lib/api-client";
import type { AuditHistoryResponse, AuditStatusResponse, ZipUploadResponse } from "@/types";

export const uploadService = {
  uploadZip: (file: File, token: string) => {
    const body = new FormData();
    body.append("file", file);
    return apiRequest<ZipUploadResponse>("/api/uploads/zip", {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
      body,
    }, 202);
  },
  getAudit: (auditId: number, token: string) => apiRequest<AuditStatusResponse>(
    `/api/uploads/audits/${auditId}`,
    { headers: { Authorization: `Bearer ${token}` } },
  ),
  listAudits: (token: string, limit = 20, offset = 0) => apiRequest<AuditHistoryResponse>(
    `/api/uploads/audits?limit=${limit}&offset=${offset}`,
    { headers: { Authorization: `Bearer ${token}` } },
  ),
};
