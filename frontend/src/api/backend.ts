import type { JamReport, Limits } from "@/components/jam/types";

const base = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export async function videoSettings(signal: AbortSignal): Promise<Limits> {
  const response = await fetch(base + "/video-settings", { signal });
  if (!response.ok) throw new Error("Video settings unavailable");
  return response.json();
}

export async function analyzeVideo(
  file: File,
  topic: string,
  target: number,
  signal?: AbortSignal,
): Promise<JamReport> {
  const body = new FormData();
  body.append("file", file);
  body.append("target_duration", String(target));
  if (topic) body.append("topic", topic);
  const response = await fetch(base + "/analyze-video", {
    method: "POST",
    body,
    signal,
  });
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : "Cannot analyze this video. Check the file and retry.",
    );
  }
  return response.json();
}

export async function analyzeAudio(file: File) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${base}/analyze`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    throw new Error("Analysis failed");
  }
  return res.json();
}
