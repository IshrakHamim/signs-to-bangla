// Finger counting for the CHOOSING state: 1-4 select, 5 (open palm) regenerates, 0 (fist) resets.
// Thumbs-up while SIGNING: "done, make sentences".
// Pure functions on MediaPipe hand landmarks ({x, y, z} normalised image coords), no DOM.

const FINGERS = [[8, 6], [12, 10], [16, 14], [20, 18]]; // [tip, pip] for index..pinky

function dist(a, b, aspect) {
  return Math.hypot((a.x - b.x) * aspect, a.y - b.y);
}

/** Number of extended fingers (0-5) on one hand. `aspect` = frame width / height. */
export function countFingers(lm, aspect = 1) {
  const d = (i, j) => dist(lm[i], lm[j], aspect);
  // A straight finger's tip is clearly further from the wrist than its middle joint;
  // a curled one folds back towards the palm.
  let n = FINGERS.filter(([tip, pip]) => d(0, tip) > d(0, pip) * 1.15).length;
  // The thumb is out when its tip is well away from the pinky base (a tucked thumb lies
  // across the palm) and it is not folded back towards the wrist.
  if (d(4, 17) > d(2, 17) * 1.15 && d(4, 0) > d(3, 0)) n += 1;
  return n;
}

/**
 * Thumbs-up: the four fingers are curled, the thumb is straight and it points up, i.e. its
 * tip is the highest point of the hand and clearly above the knuckles. Works with either
 * hand and whether the palm faces the camera or the side (a sideways fist is the usual pose).
 */
export function isThumbsUp(lm, aspect = 1) {
  const d = (i, j) => dist(lm[i], lm[j], aspect);
  const curled = FINGERS.every(([tip, pip]) => d(0, tip) < d(0, pip) * 1.15);
  if (!curled) return false;
  const straight = d(4, 2) > (d(4, 3) + d(3, 2)) * 0.9;           // thumb joints roughly in line
  const handSize = d(0, 9);                                         // wrist -> middle knuckle
  const knuckleTop = Math.min(lm[5].y, lm[9].y, lm[13].y, lm[17].y);
  const highest = lm.every((p, i) => i === 4 || lm[4].y <= p.y);
  return straight && highest && knuckleTop - lm[4].y > handSize * 0.5 && lm[4].y < lm[3].y && lm[3].y < lm[2].y;
}

/** True when any detected hand shows a thumbs-up. */
export function anyThumbsUp(hands, aspect = 1) {
  return (hands || []).some((h) => h && isThumbsUp(h, aspect));
}

/** Bounding-box area of a hand: the "most visible" hand is the largest one. */
export function handArea(lm) {
  const xs = lm.map((p) => p.x), ys = lm.map((p) => p.y);
  return (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
}

/** Finger count of the most visible hand, or null when no hand is detected. */
export function countMostVisible(hands, aspect = 1) {
  const present = (hands || []).filter(Boolean);
  if (!present.length) return null;
  const best = present.reduce((a, b) => (handArea(b) > handArea(a) ? b : a));
  return countFingers(best, aspect);
}

/**
 * Confirms a count once it is seen for `frames` consecutive frames. After confirming, the
 * same count must be broken (another count or no hand) before it can confirm again.
 */
export class FingerConfirmer {
  constructor(frames = 20) {
    this.frames = frames;
    this.reset();
  }

  reset() {
    this.count = null;
    this.run = 0;
    this.fired = false;
  }

  /** Feed one frame's count (or null). Returns {count, progress 0..1, confirmed count|null}. */
  push(count) {
    if (count === null || count !== this.count) {
      this.count = count;
      this.run = count === null ? 0 : 1;
      this.fired = false;
    } else {
      this.run += 1;
    }
    let confirmed = null;
    if (count !== null && !this.fired && this.run >= this.frames) {
      this.fired = true;
      confirmed = count;
    }
    const progress = this.fired ? 1 : Math.min(1, this.run / this.frames);
    return { count, progress, confirmed };
  }
}
