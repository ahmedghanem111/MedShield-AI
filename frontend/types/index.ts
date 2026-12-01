export interface LoginResponse { access_token: string; token_type: "bearer" | string; }
export interface CurrentUserResponse { message: string; user_id: number; }
export interface ZipUploadFile { filename: string; size: number; }
export interface ZipUploadResponse {
  message: string;
  audit_id: number;
  status: "queued";
  files_count: number;
  files: ZipUploadFile[];
}
export type AuditStatus = "queued" | "processing" | "validated" | "failed";
export interface AuditStatusResponse {
  audit_id: number;
  status: AuditStatus;
  files_count: number;
  original_filename: string;
  created_at: string;
}
export interface AuditHistoryResponse {
  items: AuditStatusResponse[];
  total: number;
  limit: number;
  offset: number;
}
