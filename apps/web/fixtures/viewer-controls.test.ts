/**
 * Headless check for the viewer's on-screen/keyboard camera controls without a
 * DOM or WebGL: the pad buttons and the key handler both call the same pure
 * camera actions, so asserting on a fake camera vector covers both paths.
 */
import { describe, expect, test } from "bun:test";
import {
  ORBIT_STEP,
  ZOOM_FACTOR,
  handleViewerKey,
  orbitCamera,
  zoomCamera,
} from "../src/lib/renderer-settings";
import type { ViewerControlActions } from "../src/lib/renderer-settings";

function vector(x: number, y: number, z: number) {
  return {
    x,
    y,
    z,
    set(nx: number, ny: number, nz: number) {
      this.x = nx;
      this.y = ny;
      this.z = nz;
    },
  };
}

const target = { x: 0, y: 0, z: 0 };

function keyEvent(key: string) {
  let prevented = false;
  return {
    event: {
      key,
      target: null,
      preventDefault: () => {
        prevented = true;
      },
    },
    wasPrevented: () => prevented,
  };
}

function actionsFor(position: ReturnType<typeof vector>): ViewerControlActions {
  return {
    orbit: (deltaTheta, deltaPhi) => orbitCamera(position, target, deltaTheta, deltaPhi),
    zoom: (factor) => zoomCamera(position, target, factor),
    reset: () => position.set(0, 0, 5),
  };
}

describe("orbitCamera", () => {
  test("keeps the distance to the target while moving the camera", () => {
    const position = vector(0, 0, 5);
    orbitCamera(position, target, ORBIT_STEP, 0);
    expect(position.x).toBeGreaterThan(0);
    expect(Math.hypot(position.x, position.y, position.z)).toBeCloseTo(5, 10);
  });

  test("clamps the polar angle instead of flipping over the pole", () => {
    const position = vector(0, 0, 5);
    for (let i = 0; i < 100; i += 1) orbitCamera(position, target, 0, -ORBIT_STEP);
    expect(position.y).toBeGreaterThan(0);
    expect(Math.hypot(position.x, position.y, position.z)).toBeCloseTo(5, 10);
  });
});

describe("zoomCamera", () => {
  test("scales the distance from the target", () => {
    const position = vector(0, 0, 5);
    zoomCamera(position, target, 1 / ZOOM_FACTOR);
    expect(position.z).toBeCloseTo(5 / ZOOM_FACTOR, 10);
    zoomCamera(position, target, ZOOM_FACTOR);
    expect(position.z).toBeCloseTo(5, 10);
  });
});

describe("handleViewerKey", () => {
  test("ArrowLeft orbits the camera left and prevents the page scroll", () => {
    const position = vector(0, 0, 5);
    const { event, wasPrevented } = keyEvent("ArrowLeft");
    expect(handleViewerKey(event, actionsFor(position))).toBe(true);
    expect(wasPrevented()).toBe(true);
    expect(position.x).toBeLessThan(0);
  });

  test("ArrowUp raises the camera", () => {
    const position = vector(0, 0, 5);
    handleViewerKey(keyEvent("ArrowUp").event, actionsFor(position));
    expect(position.y).toBeGreaterThan(0);
  });

  test("the pad buttons and the keyboard share the same actions", () => {
    const fromKey = vector(0, 0, 5);
    handleViewerKey(keyEvent("ArrowRight").event, actionsFor(fromKey));
    const fromButton = vector(0, 0, 5);
    orbitCamera(fromButton, target, ORBIT_STEP, 0); // what the → button calls
    expect([fromButton.x, fromButton.y, fromButton.z]).toEqual([
      fromKey.x,
      fromKey.y,
      fromKey.z,
    ]);
  });

  test("r resets and + zooms in", () => {
    const calls: string[] = [];
    const actions: ViewerControlActions = {
      orbit: () => calls.push("orbit"),
      zoom: (factor) => calls.push(`zoom ${factor}`),
      reset: () => calls.push("reset"),
    };
    handleViewerKey(keyEvent("r").event, actions);
    handleViewerKey(keyEvent("+").event, actions);
    expect(calls).toEqual(["reset", `zoom ${1 / ZOOM_FACTOR}`]);
  });

  test("an unhandled key is left alone (no preventDefault)", () => {
    const { event, wasPrevented } = keyEvent("x");
    expect(handleViewerKey(event, actionsFor(vector(0, 0, 5)))).toBe(false);
    expect(wasPrevented()).toBe(false);
  });
});
