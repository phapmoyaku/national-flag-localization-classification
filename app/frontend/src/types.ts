export interface Method {
  key: string;
  name: string;
  checkpoint: string;
  available: boolean;
}

export interface Sample {
  key: string;
  name: string;
  url: string;
}

export interface Config {
  methods: Method[];
  samples: Sample[];
  endpoint: string;
  selected: string;
}

export type View = "top1" | "top3" | "all";

export interface FlagPrediction {
  method: string;
  country: string;
  name: string;
  meaning: string;
  source: string;
  box: number[];
  score: number;
  score_type: "softmax" | "svm_margin";
  classes: {country: string; name: string; score: number}[];
  preview: string;
  crop: string;
  elapsed_ms: number;
}

export interface PredictionResponse {
  filename: string;
  size: [number, number];
  results: FlagPrediction[];
  missing: string[];
}
