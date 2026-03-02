export type QualityTier = 'ultra' | 'high' | 'medium' | 'low';

export interface QualityConfig {
  tier: QualityTier;
  N: number;
  useYoshida: boolean;
  bloomLevels: number;
  trailDecay: number;
}

const TIER_CONFIGS: Record<QualityTier, QualityConfig> = {
  ultra:  { tier: 'ultra',  N: 100, useYoshida: true,  bloomLevels: 4, trailDecay: 0.97 },
  high:   { tier: 'high',   N: 100, useYoshida: true,  bloomLevels: 4, trailDecay: 0.97 },
  medium: { tier: 'medium', N: 100, useYoshida: false, bloomLevels: 3, trailDecay: 0.96 },
  low:    { tier: 'low',    N: 100, useYoshida: false, bloomLevels: 2, trailDecay: 0.95 },
};

export function getTierConfig(tier: QualityTier): QualityConfig {
  return { ...TIER_CONFIGS[tier] };
}

/**
 * Auto-detect quality tier by measuring a short calibration pass.
 * Uses a heuristic based on adapter performance and frame time.
 */
export async function detectQualityTier(
  _device: GPUDevice,
  measureFrameMs: () => Promise<number>,
): Promise<QualityTier> {
  // Try ultra first
  const frameMs = await measureFrameMs();

  if (frameMs < 5) return 'ultra';
  if (frameMs < 9) return 'high';
  if (frameMs < 14) return 'medium';
  return 'low';
}

/** Adaptive quality manager — steps down if sustained frame time is high */
export class AdaptiveQuality {
  private _tier: QualityTier;
  private _config: QualityConfig;
  private _frameHistory: number[] = [];
  private readonly _histLen = 90; // 1.5s at 60fps
  private _cooldown = 0; // frames before next step-down

  onTierChange?: (config: QualityConfig) => void;

  constructor(initialTier: QualityTier = 'high') {
    this._tier = initialTier;
    this._config = getTierConfig(initialTier);
  }

  get config(): QualityConfig { return this._config; }
  get tier(): QualityTier { return this._tier; }

  update(frameMs: number) {
    this._frameHistory.push(frameMs);
    if (this._frameHistory.length > this._histLen) this._frameHistory.shift();

    if (this._cooldown > 0) { this._cooldown--; return; }

    if (this._frameHistory.length < 30) return;

    const avg = this._frameHistory.reduce((a, b) => a + b, 0) / this._frameHistory.length;

    // Step down if consistently over 22ms
    if (avg > 22) {
      this._stepDown();
    }
    // Step up only if very consistently fast (< 5ms) — conservative to avoid
    // triggering repeated _loadScene calls and GPU buffer churn.
    else if (avg < 5 && this._tier !== 'ultra') {
      this._stepUp();
    }
  }

  setTier(tier: QualityTier) {
    this._tier = tier;
    this._config = getTierConfig(tier);
    this._frameHistory = [];
    this._cooldown = 300; // 5 seconds at 60fps — prevents quality bouncing during thermal throttle
    this.onTierChange?.(this._config);
  }

  private _stepDown() {
    const tiers: QualityTier[] = ['ultra', 'high', 'medium', 'low'];
    const idx = tiers.indexOf(this._tier);
    if (idx < tiers.length - 1) {
      this.setTier(tiers[idx + 1]);
    }
  }

  private _stepUp() {
    const tiers: QualityTier[] = ['ultra', 'high', 'medium', 'low'];
    const idx = tiers.indexOf(this._tier);
    if (idx > 0) {
      this.setTier(tiers[idx - 1]);
    }
  }
}
