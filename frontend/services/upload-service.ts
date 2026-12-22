import { apiRequest } from "@/lib/api-client";
import type { AuditDetailResponse, AuditHistoryResponse, SampleItem, ZipUploadResponse } from "@/types";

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
  getAudit: (auditId: number, token: string) => apiRequest<AuditDetailResponse>(
    `/api/uploads/audits/${auditId}`,
    { headers: { Authorization: `Bearer ${token}` } },
  ),
  listAudits: (token: string, limit = 20, offset = 0) => apiRequest<AuditHistoryResponse>(
    `/api/uploads/audits?limit=${limit}&offset=${offset}`,
    { headers: { Authorization: `Bearer ${token}` } },
  ),
  getSliceImage: async (auditId: number, sliceIndex: number, kind: "preview" | "overlay" | "heatmap" | "gradcam", token: string) => {
    const response = await fetch(`/api/uploads/audits/${auditId}/slices/${sliceIndex}/${kind}`, {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
    });
    if (!response.ok) throw new Error("Could not load the result image.");
    return URL.createObjectURL(await response.blob());
  },
  listAnalyzeSamples: (token: string) => apiRequest<{ samples: SampleItem[] }>(
    "/api/analyze/samples",
    { headers: { Authorization: `Bearer ${token}` } },
  ),
  getAnalyzeSample: async (url: string, token: string) => {
    const response = await fetch(url, {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
    });
    if (!response.ok) throw new Error("Could not load the sample image.");
    return response.blob();
  },
};
