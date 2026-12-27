import { useRef, useState, type ReactNode } from "react";
import { Download, FileJson, Play, RotateCcw } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import type { JamReport } from "./types";

const label = (key: string) =>
  key.replaceAll("_", " ").replace(/^./, (s) => s.toUpperCase());
const clock = (n: number) =>
  [Math.floor(n / 60), Math.floor(n % 60)]
    .map((x) => String(x).padStart(2, "0"))
    .join(":");
const fmt = (n: number | null, unit = "") =>
  n == null ? "Unavailable" : +n.toFixed(2) + unit;
const muted = "text-sm text-slate-600 dark:text-slate-300";
const accent = "text-teal-700 dark:text-teal-300";

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <Card className="min-w-0 p-5 rounded-xl space-y-4">
      <h3 className="font-semibold tracking-tight text-lg">{title}</h3>
      {children}
    </Card>
  );
}
function Stats({ data }: { data: Record<string, string | number> }) {
  return (
    <dl className="divide-y divide-gray-200 dark:divide-gray-700">
      {Object.entries(data).map(([k, v]) => (
        <div
          key={k}
          className="flex flex-wrap justify-between gap-1 py-2 text-sm"
        >
          <dt className={muted}>{label(k)}</dt>
          <dd className="font-medium tabular-nums">{v}</dd>
        </div>
      ))}
    </dl>
  );
}
function Notes({ items }: { items: string[] }) {
  return items.length ? (
    <ul className={"list-disc pl-4 space-y-2 marker:text-teal-500 " + muted}>
      {items.map((item, i) => (
        <li key={i}>{item}</li>
      ))}
    </ul>
  ) : (
    <p className={muted}>No observations available.</p>
  );
}
function download(data: JamReport) {
  const link = document.createElement("a");
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  link.href = url;
  link.download = "vocal-persona-jam.json";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Trends({ audio }: { audio: JamReport["audio_metrics"] }) {
  const windows = audio.windows.map((w) => ({ ...w, time: clock(w.start) }));
  const charts = [
    ["wpm", "Pace · WPM"],
    ["energy_dbfs", "Energy · dBFS"],
    ["pitch_hz", "Pitch · Hz"],
  ] as const;
  return (
    <div className="grid gap-4 md:grid-cols-3">
      {charts.map(([key, title]) => (
        <Panel key={key} title={title}>
          {windows.some((w) => w[key] !== null) ? (
            <ResponsiveContainer width="100%" height={170}>
              <LineChart
                data={windows}
                margin={{ left: -17, right: 18, top: 8, bottom: 0 }}
              >
                <CartesianGrid vertical={false} strokeOpacity={0.24} />
                <XAxis dataKey="time" tick={{ fontSize: 10 }} minTickGap={20} />
                <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
                <Tooltip contentStyle={{ color: "#134e4a", fontSize: 12 }} />
                <Line
                  dataKey={key}
                  name={title}
                  stroke="#0d9488"
                  strokeWidth={2}
                  dot={{ r: 2 }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <p className={muted}>No measurements available.</p>
          )}
        </Panel>
      ))}
    </div>
  );
}

export default function Dashboard({
  report: r,
  url,
  reset,
}: {
  report: JamReport;
  url: string;
  reset: () => void;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const [time, setTime] = useState(0);
  const [unsupported, setUnsupported] = useState(false);
  const a = r.audio_metrics,
    v = r.visual_metrics,
    p = r.posture_metrics,
    g = r.gesture_metrics;
  const radar = Object.entries(r.scores)
    .filter(([, score]) => score !== null)
    .map(([key, score]) => ({ name: label(key).split(" ")[0], score }));
  const active = r.timeline.filter(
    (t) => time >= t.start_time && time < t.end_time,
  );
  const words = r.transcript.split(/\s+/);
  const frequency: Record<string, number> = {};
  a.fillers.forEach((f) => {
    frequency[f.phrase + " · " + f.kind] =
      (frequency[f.phrase + " · " + f.kind] || 0) + 1;
  });
  function seek(seconds: number) {
    if (!video.current || unsupported) return;
    video.current.currentTime = seconds;
    setTime(seconds);
    video.current.scrollIntoView({ block: "center", behavior: "smooth" });
  }

  return (
    <article className="space-y-5 text-slate-900 dark:text-slate-100 break-words">
      <header className="flex flex-wrap gap-3 justify-between items-center">
        <div className="min-w-0">
          <h2 className="text-2xl tracking-tight font-semibold">
            JAM session report
          </h2>
          <p className={muted}>
            {r.topic || "Open topic"} · {r.duration.toFixed(1)}s of{" "}
            {r.target_duration}s ·{" "}
            {r.provider?.toUpperCase() ?? "Measurement-based feedback"}
          </p>
        </div>
        <div className="print:hidden flex gap-2 flex-wrap">
          <Button size="sm" onClick={() => window.print()}>
            <Download size={15} className="mr-2" />
            Save PDF
          </Button>
          <Button size="sm" variant="outline" onClick={() => download(r)}>
            <FileJson size={16} className="mr-2" />
            JSON
          </Button>
          <Button size="sm" variant="ghost" onClick={reset}>
            <RotateCcw size={15} className="mr-2" />
            New take
          </Button>
        </div>
      </header>
      <Card className="grid md:grid-cols-2 p-5 items-center gap-3 rounded-xl">
        <div className="flex flex-wrap items-center justify-center gap-5">
          <div className="relative w-36 h-36">
            <svg
              viewBox="0 0 120 120"
              className="-rotate-90"
              aria-hidden="true"
            >
              <circle
                cx="60"
                cy="60"
                r="52"
                fill="none"
                stroke="#94a3b8"
                opacity=".18"
                strokeWidth="9"
              />
              {r.overall_score !== null && (
                <circle
                  cx="60"
                  cy="60"
                  r="52"
                  fill="none"
                  stroke="#0d9488"
                  pathLength="100"
                  strokeDasharray={r.overall_score + " 100"}
                  strokeLinecap="round"
                  strokeWidth="9"
                />
              )}
            </svg>
            <div className="absolute inset-0 flex flex-col justify-center items-center">
              <strong className="text-4xl tabular-nums">
                {r.overall_score ?? "—"}
              </strong>
              <span className={muted}>
                {r.overall_score === null ? "Unavailable" : "out of 100"}
              </span>
            </div>
          </div>
          <div>
            <h3 className="font-semibold text-lg">Overall performance</h3>
            <p className={accent}>{r.analysis_coverage}% score coverage</p>
            <p className={muted}>Coaching estimate</p>
          </div>
        </div>
        {radar.length >= 3 ? (
          <ResponsiveContainer width="100%" height={230}>
            <RadarChart data={radar} outerRadius="72%">
              <PolarGrid strokeOpacity={0.6} />
              <PolarAngleAxis dataKey="name" tick={{ fontSize: 11 }} />
              <PolarRadiusAxis
                domain={[0, 100]}
                tick={false}
                axisLine={false}
              />
              <Radar
                dataKey="score"
                fill="#14b8a6"
                fillOpacity={0.26}
                stroke="#0d9488"
                strokeWidth={2}
                isAnimationActive={false}
              />
            </RadarChart>
          </ResponsiveContainer>
        ) : (
          <p className={muted}>
            Three scored categories are needed for the radar chart.
          </p>
        )}
      </Card>

      {!!r.warnings.length && (
        <div className="rounded-xl p-4 bg-amber-50 dark:bg-amber-950/30 border border-amber-400/40">
          <h3 className="font-medium mb-2">Measurement notes</h3>
          <Notes items={r.warnings} />
        </div>
      )}
      <section
        className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3"
        aria-label="Category scores"
      >
        {Object.entries(r.score_breakdown).map(([key, item]) => (
          <Card key={key} className="report-block rounded-xl p-4 space-y-2">
            <div className="flex justify-between items-center gap-2">
              <h3 className="font-medium">{label(key)}</h3>
              <strong className={accent}>{fmt(item.score)}</strong>
            </div>
            {item.score !== null && (
              <div className="rounded-full overflow-hidden h-1.5 bg-gray-200 dark:bg-gray-700">
                <div
                  className="bg-teal-600 h-full"
                  style={{ width: item.score + "%" }}
                />
              </div>
            )}
            <p className={muted}>{item.evidence}</p>
            <p className="text-xs text-slate-500 dark:text-gray-400">
              {item.weight}% base · {item.effective_weight}% applied
            </p>
          </Card>
        ))}
      </section>

      <Panel title="Review the recording">
        <div className="grid md:grid-cols-2 print:block gap-5">
          <div className="print:hidden">
            <video
              ref={video}
              controls
              playsInline
              src={url}
              onError={() => setUnsupported(true)}
              onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
              className="w-full max-h-80 bg-black rounded-lg"
            />
            <div className={"mt-3 " + muted}>
              {unsupported
                ? "Playback unavailable in this browser. Try an H.264 MP4 for seeking."
                : active.length
                  ? active.map((t) => <p key={t.category}>{t.suggestion}</p>)
                  : "Select a moment to jump to it in the video."}
            </div>
          </div>
          <div className="report-events max-h-96 overflow-y-auto space-y-2">
            {!r.timeline.length && (
              <p className={muted}>No timestamped events detected.</p>
            )}
            {r.timeline.map((t, i) => (
              <button
                key={i}
                disabled={unsupported}
                onClick={() => seek(t.start_time)}
                aria-current={active.includes(t) ? "time" : undefined}
                className="w-full text-left p-3 border border-gray-200 dark:border-gray-700 rounded-lg aria-current:border-teal-500 aria-current:bg-teal-50 dark:aria-current:bg-teal-900/30 print:break-inside-avoid"
              >
                <span
                  className={
                    "flex text-xs font-semibold gap-1 items-center " + accent
                  }
                >
                  <Play size={12} />
                  {clock(t.start_time)} – {clock(t.end_time)} ·{" "}
                  {label(t.severity)}
                </span>
                <span className="block font-medium mt-1">{t.observation}</span>
                <span className={"block " + muted}>
                  {t.evidence} {t.suggestion}
                </span>
              </button>
            ))}
          </div>
        </div>
      </Panel>
      <Trends audio={a} />
      <div className="grid gap-4 md:grid-cols-3">
        <Panel title="Speech & pauses">
          <Stats
            data={{
              words: fmt(a.word_count),
              pace: fmt(a.wpm, " WPM"),
              speaking: fmt(a.speaking_duration, "s"),
              silence: fmt(a.silence_duration, "s"),
              pauses: fmt(a.pause_count),
              long_pauses: fmt(a.long_pause_count),
              pitch_SD: fmt(a.pitch_sd_hz, " Hz"),
              level_SD: fmt(a.loudness_sd_db, " dB"),
              clipping: fmt(a.clipping_pct, "%"),
              speech: a.speech_detection,
            }}
          />
        </Panel>
        <Panel title="Camera direction">
          {v.forward_seconds != null && (
            <div className="space-y-2" aria-label="Head direction by duration">
              {["forward", "left", "right", "down", "up"].map((key) => {
                const seconds = v[key + "_seconds"];
                if (seconds == null) return null;
                return (
                  <div key={key} className="grid grid-cols-[4rem_1fr_4rem] items-center gap-2 text-sm">
                    <span>{label(key)}</span>
                    <div className="rounded-full bg-slate-200 dark:bg-slate-700 h-2 overflow-hidden">
                      <div className="h-full bg-teal-600" style={{ width: (seconds / r.duration) * 100 + "%" }} />
                    </div>
                    <span className="text-right tabular-nums">{fmt(seconds, "s")}</span>
                  </div>
                );
              })}
            </div>
          )}
          <Stats
            data={{
              face_detected: fmt(v.detection_pct, "%"),
              usable_face: fmt(v.visibility_pct, "%"),
              forward_share: fmt(v.camera_facing_pct, "%"),
              centered: fmt(v.centered_pct, "%"),
              cropped: fmt(v.out_of_frame_seconds, "s"),
              undetected: fmt(v.undetected_seconds, "s"),
            }}
          />
          <p className={muted}>
            Estimated head direction in usable frames. Eye contact is unknown.
          </p>
        </Panel>
        <Panel title="Posture & gestures">
          <Stats
            data={{
              upper_body: fmt(p.visibility_pct, "%"),
              stable: fmt(p.stability_pct, "%"),
              shoulder_tilt: fmt(p.shoulder_tilt_deg, "°"),
              sway: fmt(p.sway_seconds, "s"),
              hands_visible: fmt(g.visibility_pct, "%"),
              gestures_per_min: fmt(g.gestures_per_minute),
              motion: fmt(g.intensity_per_sec, " widths/s"),
              repeated_bouts: fmt(g.repetitive_bouts),
            }}
          />
        </Panel>
      </div>
      <Panel title="Transcript">
        <div className="grid md:grid-cols-[1fr_15rem] gap-6">
          <p className="leading-8">
            {!r.transcript
              ? "Transcript unavailable."
              : words.map((word, i) => {
                  const filler = a.fillers.find(
                    (f) => i >= f.index && i < f.index + f.length,
                  );
                  return (
                    <span key={i}>
                      {filler ? (
                        <mark
                          className={
                            filler.kind === "clear"
                              ? "bg-amber-200"
                              : "bg-sky-200"
                          }
                        >
                          {word}
                        </mark>
                      ) : (
                        word
                      )}{" "}
                    </span>
                  );
                })}
          </p>
          <div className="space-y-2">
            <h4 className="font-medium">Filler frequency</h4>
            <p className={muted}>
              <mark className="bg-amber-200">Clear</mark> {fmt(a.filler_count)}{" "}
              · <mark className="bg-sky-200">Possible</mark>{" "}
              {fmt(a.possible_filler_count)}
            </p>
            <Stats data={frequency} />
            <p className={muted}>
              Immediate repeats ·{" "}
              {a.repeated_words?.join(", ") ||
                (a.repeated_words ? "None" : "Unavailable")}
            </p>
          </div>
        </div>
      </Panel>
      <div className="grid gap-4 md:grid-cols-3">
        <Panel title="Strengths">
          <Notes items={r.strengths} />
        </Panel>
        <Panel title="Areas to improve">
          <Notes
            items={[
              ...(r.content_analysis?.weaknesses ?? []),
              ...r.improvements,
            ]}
          />
        </Panel>
        <Panel title="Practice drills">
          <Notes items={r.practice_exercises} />
        </Panel>
      </div>
      <Panel title="Agent feedback">
        <div className="grid md:grid-cols-2 gap-5">
          {Object.entries(r.agent_results).map(([key, value]) => (
            <div key={key}>
              <h4 className={"font-medium mb-1 " + accent}>{label(key)}</h4>
              <p className={muted}>{value}</p>
            </div>
          ))}
        </div>
      </Panel>
      {r.content_analysis && (
        <div className="grid gap-4 md:grid-cols-2">
          <Panel title="Content review">
            <Stats
              data={Object.fromEntries(
                Object.entries(r.content_analysis.ratings).map(([key, n]) => [
                  key,
                  n === null ? "Not assessed" : fmt(n, " / 100"),
                ]),
              )}
            />
          </Panel>
          <Panel title="Suggested revisions">
            <h4 className={accent}>Opening</h4>
            <p>{r.content_analysis.opening}</p>
            <h4 className={accent}>Conclusion</h4>
            <p>{r.content_analysis.conclusion}</p>
            {r.content_analysis.corrections.map((c, i) => (
              <div key={i}>
                <p className={muted}>{c.original}</p>
                <p>→ {c.revision}</p>
              </div>
            ))}
          </Panel>
        </div>
      )}
      <Panel title="One-minute practice draft">
        <p className="leading-relaxed whitespace-pre-wrap">
          {r.improved_speech || "No validated revision available."}
        </p>
      </Panel>
      <p className={muted}>
        Processed in {r.processing_time.toFixed(1)} seconds. Review AI
        suggestions for accuracy before using them.
      </p>
    </article>
  );
}
