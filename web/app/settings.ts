// The settings of the page as options of `instantgs train`.
type Schedule = Record<'sh_degree_iterations' | 'res_downscale_until_iter' | 'batch_size_until_iter' |
  'densify_from_iter' | 'densify_until_iter' | 'densification_interval' | 'structure_densification_interval' |
  'opacity_reset_after_structure_densify' | 'opacity_entropy_window' | 'freq_stats_interval' | 'prune_iterations',
  number[]>;

interface Preset {
  steps: number;       // the length the schedule was tuned for
  grain: number;       // lengths are multiples of this: density events that coincide must still do so when scaled
  schedule: Schedule;  // everything that is counted in steps
  other: string;
  work: number[];      // the part of the time that has passed after 0, 10, ... 100% of the steps, measured on truck
  memory: number;      // truck's real peak divided by the estimate of the 'scene' event
}

/** standard: the defaults of src/data/schedule.h. high: the quality preset of src/cli/cmd_eval.cpp. */
export const presets = {
  standard: {
    steps: 1000, grain: 50, other: '', memory: 1,
    work: [0, 0.04, 0.09, 0.13, 0.19, 0.25, 0.34, 0.55, 0.75, 0.87, 1],
    schedule: {
      sh_degree_iterations: [150, 350, 550], res_downscale_until_iter: [400, 600], batch_size_until_iter: [800],
      densify_from_iter: [60], densify_until_iter: [700], densification_interval: [40],
      structure_densification_interval: [200], opacity_reset_after_structure_densify: [50],
      opacity_entropy_window: [100], freq_stats_interval: [20], prune_iterations: [500, 750],
    },
  },
  high: {
    steps: 1600, grain: 80, memory: 1.5,
    work: [0, 0.04, 0.08, 0.11, 0.18, 0.29, 0.5, 0.62, 0.75, 0.87, 1],
    other: '--batch_sizes 8 2 --res_downscales 8 4 2 --prune_min_opacity 0.01 --optimizer_prune_fraction 0.1 ' +
      '--lambda_opacity_entropy 0.001 --densify_grad_consistency_threshold_mult 1.15 ' +
      '--structure_child_scale_power 0.5 --densify_child_shrink 0.2 --densify_child_opacity_scale 0.5 ' +
      '--position_lr_final 0.000001 ' +
      '--scaling_lr_init 0.02 --scaling_lr_final 0.005 --lambda_l2 15',
    schedule: {
      sh_degree_iterations: [50, 150, 300], res_downscale_until_iter: [400, 500, 750], batch_size_until_iter: [900],
      densify_from_iter: [60], densify_until_iter: [900], densification_interval: [40],
      structure_densification_interval: [100], opacity_reset_after_structure_densify: [50],
      opacity_entropy_window: [100], freq_stats_interval: [20],
      prune_iterations: [400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000],
    },
  },
} satisfies Record<string, Preset>;
export type PresetName = keyof typeof presets;

export const MAX_STEPS = 30000;
/** The nearest number of steps that the preset's schedule can be scaled to. */
export function validSteps(name: PresetName, steps: number) {
  const { grain, steps: usual } = presets[name];
  if (!Number.isFinite(steps)) return usual;
  return Math.round(Math.min(MAX_STEPS, Math.max(200, steps)) / grain) * grain;
}

export interface Settings {
  resolution: string;  // -r: -1, 1, 2, 4 or 8, or "auto", which main.ts replaces
  preset: PresetName;
  steps: number;
  white: boolean;
  holdBack: boolean;
  extra: string;       // comes last, so it overrides the rest
}

export function optionsOf(s: Settings): string[] {
  const preset: Preset = presets[s.preset], factor = s.steps / preset.steps;
  const options = ['-r', s.resolution, '--iterations', String(s.steps), ...preset.other.split(' ').filter(Boolean)];
  for (const [name, values] of Object.entries(preset.schedule))
    options.push(`--${name}`, ...values.map(v => String(Math.max(1, Math.round(v * factor)))));
  if (s.white) options.push('--white_background');
  if (s.holdBack) options.push('--eval');
  return [...options, ...[...s.extra.matchAll(/"([^"]*)"|\S+/g)].map(m => m[1] ?? m[0])];
}

/** The folder of the photos in the scene: "images" or what -i says. */
export function photoFolder(options: string[]) {
  const at = options.findLastIndex(o => o === '-i' || o === '--images');
  return at >= 0 ? options[at + 1] ?? 'images' : 'images';
}
