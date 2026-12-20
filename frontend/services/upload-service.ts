import { apiRequest } from "@/lib/api-client";
import type { AuditDetailResponse, AuditHistoryResponse, ZipUploadResponse } from "@/types";

export const uploadService = {
  uploadScan: (file: File, token: string) => {
    const body = new FormData();
    body.append("file", file);
    return apiRequest<ZipUploadResponse>("/api/uploads", {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
      body,
    }, 202);
  },
  uploadZip: (file: File, token: string) => uploadService.uploadScan(file, token),
  getAudit: (auditId: number, token: string) => apiRequest<AuditDetailResponse>(
    `/api/uploads/audits/${auditId}`,
    { headers: { Authorization: `Bearer ${token}` } },
  ),
  listAudits: (token: string, limit = 20, offset = 0) => apiRequest<AuditHistoryResponse>(
    `/api/uploads/audits?limit=${limit}&offset=${offset}`,
    { headers: { Authorization: `Bearer ${token}` } },
  ),
  getSliceImage: async (auditId: number, sliceIndex: number, kind: "preview" | "overlay" | "heatmap", token: string) => {
    const response = await fetch(`/api/uploads/audits/${auditId}/slices/${sliceIndex}/${kind}`, {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
    });
    if (!response.ok) throw new Error("Could not load the result image.");
    return URL.createObjectURL(await response.blob());
  },
};
