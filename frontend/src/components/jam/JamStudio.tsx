import { lazy, Suspense, useEffect, useRef, useState } from "react";
import {
  Camera,
  FileVideo,
  LoaderCircle,
  RotateCcw,
  Square,
  UploadCloud,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { analyzeVideo, videoSettings } from "@/api/backend";
import type { JamReport, Limits } from "./types";
const Dashboard = lazy(() => import("./Dashboard"));

type Phase =
  "idle" | "permission" | "countdown" | "recording" | "stopping" | "analyzing";
const formats = ".mp4,.mov,.webm,.mkv,.avi";
const mb = (bytes: number) => +(bytes / 1048576).toFixed(1);

export default function JamStudio() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [limits, setLimits] = useState<Limits>({
    minimum: 5,
    maximum: 300,
    max_bytes: 209715200,
    local_only: false,
  });
  const [topic, setTopic] = useState("");
  const [target, setTarget] = useState(60);
  const [file, setFile] = useState<File>();
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  const [result, setResult] = useState<JamReport>();
  const [seconds, setSeconds] = useState(0);
  const [drag, setDrag] = useState(false);
  const [unsupported, setUnsupported] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const camera = useRef<HTMLVideoElement>(null);
  const controller = useRef<AbortController | null>(null);
  const cleanup = useRef<() => void>(() => {});
  const busy = phase !== "idle";
  const live = busy && phase !== "analyzing";
  const canRecord =
    typeof MediaRecorder !== "undefined" &&
    !!navigator.mediaDevices?.getUserMedia;

  useEffect(() => {
    const abort = new AbortController();
    controller.current = abort;
    videoSettings(abort.signal)
      .then(setLimits)
      .catch(() => {});
    return () => {
      abort.abort();
      cleanup.current();
    };
  }, []);

  useEffect(() => {
    if (!file) return;
    const local = URL.createObjectURL(file);
    setUrl(local);
    return () => URL.revokeObjectURL(local);
  }, [file]);

  function choose(next?: File) {
    setError("");
    setResult(undefined);
    setUnsupported(false);
    if (next && (next.size > limits.max_bytes || !next.size)) {
      setError(`Choose a nonempty video up to ${mb(limits.max_bytes)} MB.`);
      return;
    }
    setFile(next);
    if (!next) setUrl("");
  }

  async function record() {
    choose();
    setPhase("permission");
    let cancelled = false;
    let stream: MediaStream | undefined;
    let timer = 0;
    let stopTimer = 0;
    let recorder: MediaRecorder | undefined;
    function release() {
      window.clearInterval(timer);
      window.clearTimeout(stopTimer);
      stream?.getTracks().forEach((track) => track.stop());
    }
    cleanup.current = () => {
      cancelled = true;
      if (recorder?.state === "recording") recorder.stop();
      release();
    };
    function fail() {
      cleanup.current();
      setPhase("idle");
      setError(
        "Could not record. Check camera and microphone permissions and use HTTPS or localhost.",
      );
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: true,
      });
      if (cancelled) {
        release();
        return;
      }
      if (camera.current) camera.current.srcObject = stream;
      const mimeType = [
        "video/webm;codecs=vp8,opus",
        "video/webm",
        "video/mp4",
      ].find((t) => MediaRecorder.isTypeSupported(t));
      recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      const chunks: Blob[] = [];
      let bytes = 0;
      recorder.ondataavailable = (e) => {
        if (cancelled || !e.data.size) return;
        bytes += e.data.size;
        if (bytes > limits.max_bytes) {
          cleanup.current();
          setPhase("idle");
          setError("Recording exceeds the size limit. Try a shorter take.");
          return;
        }
        chunks.push(e.data);
      };
      recorder.onerror = fail;
      recorder.onstop = () => {
        release();
        if (cancelled) return;
        cleanup.current = () => {};
        stop.current = () => {};
        const type = recorder?.mimeType || chunks[0]?.type || "video/webm";
        choose(
          new File(
            chunks,
            ["jam", type.includes("mp4") ? "mp4" : "webm"].join("."),
            { type },
          ),
        );
        setPhase("idle");
      };
      setSeconds(3);
      setPhase("countdown");
      const start = performance.now() + 3000;
      timer = window.setInterval(() => {
        const now = performance.now();
        if (now < start) {
          setSeconds(Math.ceil((start - now) / 1000));
          return;
        }
        window.clearInterval(timer);
        try {
          recorder!.start(1000);
        } catch {
          fail();
          return;
        }
        setSeconds(target);
        setPhase("recording");
        const end = now + target * 1000;
        timer = window.setInterval(
          () =>
            setSeconds(
              Math.max(0, Math.ceil((end - performance.now()) / 1000)),
            ),
          200,
        );
        const finish = () => {
          if (recorder?.state === "recording") {
            setPhase("stopping");
            recorder.stop();
            release();
          }
        };
        stopTimer = window.setTimeout(finish, target * 1000);
        stop.current = finish;
      }, 100);
    } catch {
      if (!cancelled) fail();
    }
  }
  const stop = useRef<() => void>(() => {});

  async function submit() {
    if (!file) return;
    setError("");
    setPhase("analyzing");
    try {
      setResult(
        await analyzeVideo(
          file,
          topic.trim(),
          target,
          controller.current?.signal,
        ),
      );
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Analysis failed. Please retry.",
      );
    } finally {
      setPhase("idle");
    }
  }

  if (result)
    return (
      <Suspense fallback={<p role="status">Opening report…</p>}>
        <Dashboard report={result} url={url} reset={() => choose()} />
      </Suspense>
    );

  return (
    <section className="text-slate-900 dark:text-slate-100">
      <Card className="overflow-hidden rounded-2xl">
        <div className="p-5 sm:p-7 border-b border-gray-200 dark:border-gray-700">
          <h2 className="text-2xl font-semibold tracking-tight">
            Just a Minute
          </h2>
          <p className="mt-1 text-sm text-gray-500 dark:text-gray-300">
            Make one point, give an example and close with a takeaway.
          </p>
        </div>
        <div className="grid md:grid-cols-[1.4fr_1fr] gap-6 p-5 sm:p-7">
          <div className="min-w-0 flex flex-col gap-3">
            <input
              hidden
              type="file"
              accept={formats}
              ref={input}
              onChange={(e) => {
                if (e.target.files?.[0]) choose(e.target.files[0]);
                e.target.value = "";
              }}
            />
            {live ? (
              <div className="relative rounded-xl overflow-hidden bg-slate-950">
                <video
                  ref={camera}
                  autoPlay
                  playsInline
                  muted
                  className="w-full aspect-video object-contain"
                />
                <div className="absolute inset-x-0 bottom-3 text-center text-white">
                  <span
                    role="status"
                    className="rounded-full px-4 py-2 bg-black/70"
                  >
                    {phase === "permission"
                      ? "Waiting for permission"
                      : phase === "countdown"
                        ? `Starting in ${seconds}`
                        : phase === "stopping"
                          ? "Finishing…"
                          : `Recording · ${seconds}s left`}
                  </span>
                </div>
              </div>
            ) : file ? (
              <>
                <video
                  controls
                  playsInline
                  src={url || undefined}
                  onError={() => setUnsupported(true)}
                  className="w-full max-h-80 bg-black rounded-xl"
                />
                <p className="flex items-center gap-2 text-sm">
                  <FileVideo size={16} />
                  <span className="truncate">{file.name}</span> ·{" "}
                  {mb(file.size)} MB
                </p>
                {unsupported && (
                  <p className="text-sm">
                    Your browser cannot preview this format. Analysis is still
                    available.
                  </p>
                )}
              </>
            ) : (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDrag(true);
                }}
                onDragLeave={() => setDrag(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDrag(false);
                  choose(e.dataTransfer.files[0]);
                }}
                className={`flex-1 rounded-xl border-2 border-dashed flex flex-col items-center text-center justify-center gap-3 py-10 px-3 ${drag ? "border-teal-600 bg-teal-100 dark:bg-teal-900" : "border-teal-600/40 bg-teal-50/60 dark:bg-teal-900/10"}`}
              >
                <UploadCloud
                  size={36}
                  className="text-teal-600 dark:text-teal-300"
                />
                <h3 className="font-semibold">Drop a video here</h3>
                <p className="text-xs text-gray-500 dark:text-gray-300">
                  MP4, MOV, AVI, WebM or MKV · up to {mb(limits.max_bytes)} MB
                  <br />
                  {limits.minimum}–{limits.maximum} seconds
                </p>
                <Button
                  variant="outline"
                  onClick={() => input.current?.click()}
                >
                  Browse files
                </Button>
              </div>
            )}
            {live ? (
              <Button
                variant="destructive"
                disabled={phase === "stopping"}
                onClick={() => {
                  if (phase === "recording") stop.current();
                  else {
                    cleanup.current();
                    setPhase("idle");
                  }
                }}
              >
                <Square size={16} className="mr-2" />
                {phase === "recording" ? "Stop recording" : "Cancel"}
              </Button>
            ) : (
              canRecord && (
                <Button variant="outline" disabled={busy} onClick={record}>
                  <Camera className="mr-2" size={16} />
                  {file ? "Retake recording" : "Record video"}
                </Button>
              )
            )}
          </div>
          <div className="flex flex-col gap-5">
            <label className="text-sm font-medium">
              JAM topic <span className="text-gray-500">(optional)</span>
              <input
                disabled={busy}
                className="mt-2 block w-full border border-gray-300 dark:border-gray-600 rounded-lg px-3 py-2.5 bg-transparent"
                maxLength={300}
                placeholder="What are you speaking about?"
                value={topic}
                onChange={(e) => setTopic(e.target.value)}
              />
            </label>
            <label className="text-sm font-medium">
              Target duration
              <select
                disabled={busy}
                className="mt-2 block w-full border border-gray-300 dark:border-gray-600 rounded-lg px-3 py-2.5 bg-white dark:bg-gray-800"
                value={target}
                onChange={(e) => setTarget(+e.target.value)}
              >
                {[30, 45, 60, 90, 120, 180, 300]
                  .filter(
                    (n) =>
                      n === target ||
                      (n >= limits.minimum && n <= limits.maximum),
                  )
                  .map((n) => (
                    <option key={n} value={n}>
                      {n} seconds{n === 60 ? " · Standard JAM" : ""}
                    </option>
                  ))}
              </select>
            </label>
            <p className="text-xs leading-relaxed text-gray-500 dark:text-gray-300">
              The server deletes temporary files after analysis.{" "}
              {limits.local_only
                ? "Local-only mode is enabled on the server."
                : "The transcript, topic and measurement summaries may be sent to NVIDIA for coaching."}
            </p>
            <div className="flex gap-2 mt-auto">
              <Button
                className="flex-1"
                disabled={!file || busy}
                onClick={submit}
              >
                {phase === "analyzing" ? (
                  <>
                    <LoaderCircle className="mr-2 animate-spin" size={17} />
                    Analyzing…
                  </>
                ) : error && file ? (
                  "Retry analysis"
                ) : (
                  "Analyze video"
                )}
              </Button>
              <Button
                variant="outline"
                disabled={busy}
                onClick={() => {
                  choose();
                  setTopic("");
                  setTarget(60);
                }}
              >
                <RotateCcw size={14} className="mr-1" />
                Reset
              </Button>
            </div>
          </div>
        </div>
      </Card>
      {error && (
        <p role="alert" className="mt-4 text-red-700 dark:text-red-300">
          {error}
        </p>
      )}
      {phase === "analyzing" && (
        <p role="status" className="text-sm mt-4 text-center">
          Processing your recording. This can take several minutes on CPU. Keep
          this tab open.
        </p>
      )}
    </section>
  );
}
