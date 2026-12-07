import { ModelRecognizer } from './model';
import { RuleRecognizer } from './rules';
import type { Recognizer } from './types';

export type { Guess, ModelConfig, RecognizeOptions, Recognizer } from './types';

/** Load the trained model from public/model/ if present, otherwise the rule-based fallback. */
export async function loadRecognizer(): Promise<Recognizer> {
  return (await ModelRecognizer.load()) ?? new RuleRecognizer();
}

export type Verdict = 'correct' | 'close' | 'retry' | 'nohands';

/**
 * Turn guesses into game feedback.
 * `threshold` (0..1, from the Sensitivity setting) is the minimum score for "correct".
 */
export function judge(
  guesses: { sign: string; score: number }[],
  target: string,
  threshold: number,
  approximate = false,
): Verdict {
  if (guesses.length === 0) return 'nohands';
  const rank = guesses.findIndex((g) => g.sign === target);
  const score = rank >= 0 ? guesses[rank].score : 0;
  if (approximate) return score >= threshold ? 'correct' : score >= threshold * 0.6 ? 'close' : 'retry';
  if (rank === 0 && score >= threshold) return 'correct';
  if ((rank >= 0 && rank < 3) || score >= threshold * 0.5) return 'close';
  return 'retry';
}
