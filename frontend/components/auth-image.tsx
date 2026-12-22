"use client";

import { useEffect, useState } from "react";
import { uploadService } from "@/services/upload-service";

export function AuthImage({
  auditId,
  sliceIndex,
  kind,
  token,
  alt,
  className = "",
}: {
  auditId: number;
  sliceIndex: number;
  kind: "preview" | "overlay" | "heatmap" | "gradcam";
  token: string;
  alt: string;
  className?: string;
}) {
  const [url, setUrl] = useState("");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    let objectUrl = "";
    setFailed(false);
    uploadService.getSliceImage(auditId, sliceIndex, kind, token)
      .then((nextUrl) => {
        if (!active) {
          URL.revokeObjectURL(nextUrl);
          return;
        }
        objectUrl = nextUrl;
        setUrl(nextUrl);
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [auditId, sliceIndex, kind, token]);

  if (failed) {
    return <div className={`grid place-items-center bg-[#0d1728] text-xs text-slate-500 ${className}`}>Image unavailable</div>;
  }
  if (!url) {
    return <div className={`animate-pulse bg-slate-800 ${className}`} />;
  }
  return <img src={url} alt={alt} className={className} />;
}
