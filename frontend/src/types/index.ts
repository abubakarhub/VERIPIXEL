type PixelRect = [x: number, y: number, width: number, height: number];

export interface CopyRegions {
  source: PixelRect;
  destination: PixelRect;
}

interface KnownEdit {
  kind: "copy-move" | "splice" | "brightness";
  description: string;
  original_url: string;
  mask_url: string;
  copy_regions?: CopyRegions;
}

export interface Sample {
  id: string;
  name: string;
  filename: string;
  url: string;
  width: number;
  height: number;
  description: string;
  known_edit?: KnownEdit | null;
  known_ai?: boolean;
}

export interface HistoryEntry {
  id: string;
  filename: string;
  created_at: string;
  score: number | null;
  status: string;
  width: number;
  height: number;
  elapsed_ms: number;
  thumbnail_url: string;
}

export interface Detector {
  score: number | null;
  applicable: boolean;
  explanation: string;
  parameters: Record<string, unknown>;
  features: Record<string, unknown>;
  elapsed_ms: number;
  matched_pairs?: number[][];
  regions?: {box_a:number[]; box_b:number[]; inliers:number}[];
}

export interface Analysis {
  id: string;
  filename: string;
  sha256: string;
  image_format: string;
  width: number;
  height: number;
  elapsed_ms: number;
  created_at: string;
  preview_url: string;
  original_url: string;
  maps: Record<string, string>;
  detectors: Record<string, Detector>;
  fusion: {score:number|null;status:string;coverage:number;explanation:string;weights:Record<string,number>;
    highlight_model?:string; highlight_pixels?:number};
  metadata: Record<string, unknown>;
  histogram: number[];
  versions: Record<string,string>;
  known_edit?: KnownEdit;
  ai_training?: {
    label: "ai" | "real" | null;
    match: "ai" | "real" | null;
    adjusted?: {score: number; evidence: number; model: string};
  };
  ai_origin?: {
    model: string;
    score: number | null;
    status: "verified_ai" | "likely_ai" | "inconclusive" | "unavailable";
    message: string;
    proof?: {signer: string | null; tool: string | null};
  };
  trained_fusion?: {algorithm:string;score:number;description:string;training_dataset:string};
}
