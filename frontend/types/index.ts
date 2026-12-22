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
export type AuditStatus = "queued" | "processing" | "validated" | "completed" | "failed";
export interface AuditStatusResponse {
  audit_id: number;
  status: AuditStatus;
  files_count: number;
  original_filename: string;
  created_at: string;
  overall_is_fake?: boolean | null;
  overall_has_tumor?: boolean | null;
  slices_count?: number | null;
}
export interface AuditHistoryResponse {
  items: AuditStatusResponse[];
  total: number;
  limit: number;
  offset: number;
}
export interface SliceResult {
  index: number;
  name: string;
  source_filename: string;
  slice_index: number | null;
  prob_tumor: number;
  prob_fake: number;
  has_tumor: boolean;
  is_fake: boolean;
  mask_pixels: number;
  heatmap_mean: number;
  bboxes: number[][];
  reason: string;
  decision: string;
  tumor_type?: string | null;
  tumor_type_label?: string | null;
  tumor_type_confidence?: number | null;
  tumor_type_probabilities?: Record<string, number> | null;
  diagnosis_withheld?: boolean;
  authenticity_score?: number | null;
}
export interface AuditSummary {
  slices_count: number;
  fake_count: number;
  tumor_count: number;
  overall_is_fake: boolean;
  overall_has_tumor: boolean;
  overall_decision: string;
  model_name: string;
  mean_fake_probability: number;
  mean_tumor_probability: number;
  diagnosis_withheld?: boolean;
}

export type SampleItem = {
  id: string;
  kind: string;
  filename: string;
  url: string;
};
export interface AuditDetailResponse extends AuditStatusResponse {
  error_message?: string | null;
  summary?: AuditSummary | null;
  slices: SliceResult[];
}
