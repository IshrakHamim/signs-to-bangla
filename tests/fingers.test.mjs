// node --test tests/fingers.test.mjs — synthetic hands with a known number of extended fingers.
import { test } from "node:test";
import assert from "node:assert/strict";
import { countFingers, countMostVisible, FingerConfirmer } from "../web/fingers.js";

// Upright hand, wrist at the bottom (image y grows downwards); scale s, offset (ox, oy).
function hand(extended, thumbOut, s = 0.1, ox = 0.5, oy = 0.8) {
  const p = new Array(21);
  const at = (i, x, y) => (p[i] = { x: ox + x * s, y: oy + y * s, z: 0 });
  at(0, 0, 0);
  at(1, 0.35, -0.3); at(2, 0.55, -0.5);
  if (thumbOut) { at(3, 0.75, -0.7); at(4, 0.95, -0.9); } else { at(3, 0.45, -0.75); at(4, 0.2, -0.8); }
  [-0.3, -0.1, 0.1, 0.3].reverse().forEach((x, k) => {   // index (k=0) .. pinky (k=3)
    const b = 5 + 4 * k;
    at(b, x, -1);
    if (extended[k]) { at(b + 1, x, -1.5); at(b + 2, x, -1.8); at(b + 3, x, -2.1); }
    else { at(b + 1, x, -1.4); at(b + 2, x, -1.2); at(b + 3, x, -1.0); }
  });
  return p;
}

test("counts 0-5 fingers", () => {
  assert.equal(countFingers(hand([0, 0, 0, 0], false)), 0);
  assert.equal(countFingers(hand([1, 0, 0, 0], false)), 1);
  assert.equal(countFingers(hand([1, 1, 0, 0], false)), 2);
  assert.equal(countFingers(hand([1, 1, 1, 0], false)), 3);
  assert.equal(countFingers(hand([1, 1, 1, 1], false)), 4);
  assert.equal(countFingers(hand([1, 1, 1, 1], true)), 5);
  assert.equal(countFingers(hand([0, 0, 0, 0], true)), 1);
});

test("aspect ratio does not change an upright count", () => {
  assert.equal(countFingers(hand([1, 1, 0, 0], false), 16 / 9), 2);
});

test("most visible hand is the largest; no hand -> null", () => {
  const small = hand([1, 0, 0, 0], false, 0.05, 0.2);
  const big = hand([1, 1, 1, 0], false, 0.15, 0.7);
  assert.equal(countMostVisible([small, big]), 3);
  assert.equal(countMostVisible([null, small]), 1);
  assert.equal(countMostVisible([null, null]), null);
});

test("confirmer needs N identical frames and fires once", () => {
  const c = new FingerConfirmer(3);
  assert.equal(c.push(2).confirmed, null);
  assert.equal(c.push(2).confirmed, null);
  const r = c.push(2);
  assert.equal(r.confirmed, 2);
  assert.equal(r.progress, 1);
  assert.equal(c.push(2).confirmed, null);         // held: no repeat
  assert.equal(c.push(3).progress, 1 / 3);         // change restarts
  c.push(null);                                    // hand gone breaks the run
  assert.equal(c.push(3).confirmed, null);
  c.push(3);
  assert.equal(c.push(3).confirmed, 3);
});
