"use client";
import { useState } from "react";
import type { ChangeEvent, DragEvent } from "react";

const MAX_BYTES = 80 * 1024 * 1024;
const ALLOWED = [
  ".zip", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp",
  ".dcm", ".dicom", ".nii", ".nii.gz", ".h5", ".hdf5",
];

export const SCAN_ACCEPT = ALLOWED.join(",");

export function fileExtension(name: string) {
  const lower = name.toLowerCase();
  if (lower.endsWith(".nii.gz")) return ".nii.gz";
  const index = lower.lastIndexOf(".");
  return index >= 0 ? lower.slice(index) : "";
}

export function useScanFile() {
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  function accept(candidate?: File) {
    setError("");
    if (!candidate) return;
    const extension = fileExtension(candidate.name);
    if (!ALLOWED.includes(extension)) {
      setFile(null);
      setError("Upload a ZIP, PNG, JPG, DICOM, NIfTI, or HDF5 MRI file.");
      return;
    }
    if (candidate.size > MAX_BYTES) {
      setFile(null);
      setError("The file must be 80 MB or smaller.");
      return;
    }
    if (candidate.size === 0) {
      setFile(null);
      setError("This file is empty. Choose a different scan.");
      return;
    }
    setFile(candidate);
  }

  return {
    file, error, dragging, accept,
    onChange: (event: ChangeEvent<HTMLInputElement>) => accept(event.target.files?.[0]),
    onDragOver: (event: DragEvent<HTMLElement>) => { event.preventDefault(); setDragging(true); },
    onDragLeave: () => setDragging(false),
    onDrop: (event: DragEvent<HTMLElement>) => {
      event.preventDefault();
      setDragging(false);
      accept(event.dataTransfer.files[0]);
    },
    clear: () => { setFile(null); setError(""); },
  };
}
