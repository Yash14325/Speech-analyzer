export type Limits = {
  minimum: number;
  maximum: number;
  max_bytes: number;
  local_only: boolean;
};
type Numeric = Record<string, number | null>;
type Note = {
  start_time: number;
  end_time: number;
  category: string;
  observation: string;
  suggestion: string;
  evidence: string;
  severity: string;
};
export type JamReport = {
  duration: number;
  target_duration: number;
  topic: string | null;
  overall_score: number | null;
  analysis_coverage: number;
  transcript: string;
  provider: string | null;
  audio_metrics: {
    speaking_duration: number | null;
    silence_duration: number | null;
    wpm: number | null;
    word_count: number | null;
    pause_count: number | null;
    long_pause_count: number | null;
    pitch_sd_hz: number | null;
    loudness_sd_db: number | null;
    clipping_pct: number | null;
    speech_detection: string;
    repeated_words: string[] | null;
    filler_count: number | null;
    possible_filler_count: number | null;
    fillers: {
      phrase: string;
      index: number;
      length: number;
      kind: string;
      start: number | null;
    }[];
    windows: {
      start: number;
      end: number;
      wpm: number | null;
      pitch_hz: number | null;
      energy_dbfs: number;
    }[];
  };
  visual_metrics: Numeric;
  posture_metrics: Numeric;
  gesture_metrics: {
    visibility_pct: number | null;
    gestures_per_minute: number | null;
    intensity_per_sec: number | null;
    repetitive_bouts: number | null;
  };
  scores: Numeric;
  score_breakdown: Record<
    string,
    {
      score: number | null;
      weight: number;
      effective_weight: number;
      evidence: string;
    }
  >;
  content_analysis: null | {
    ratings: Numeric;
    opening: string;
    conclusion: string;
    weaknesses: string[];
    corrections: { original: string; revision: string }[];
  };
  timeline: Note[];
  agent_results: Record<string, string>;
  strengths: string[];
  improvements: string[];
  practice_exercises: string[];
  improved_speech: string;
  processing_time: number;
  warnings: string[];
};
