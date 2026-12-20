"use client";
import { useState } from "react";
import type { ChangeEvent, DragEvent } from "react";

const MAX_BYTES = 25 * 1024 * 1024;
export function useZipFile() {
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  function accept(candidate?: File) {
    setError("");
    if (!candidate) return;
    if (!candidate.name.toLowerCase().endsWith(".zip")) { setFile(null); setError("Choose a ZIP archive to continue."); return; }
    if (candidate.size > MAX_BYTES) { setFile(null); setError("The ZIP archive must be 25 MB or smaller."); return; }
    if (candidate.size === 0) { setFile(null); setError("This file is empty. Choose a different archive."); return; }
    setFile(candidate);
  }
  return {
    file, error, dragging, accept,
    onChange: (event: ChangeEvent<HTMLInputElement>) => accept(event.target.files?.[0]),
    onDragOver: (event: DragEvent<HTMLElement>) => { event.preventDefault(); setDragging(true); },
    onDragLeave: () => setDragging(false),
    onDrop: (event: DragEvent<HTMLElement>) => { event.preventDefault(); setDragging(false); accept(event.dataTransfer.files[0]); },
    clear: () => { setFile(null); setError(""); },
  };
}
