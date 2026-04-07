import React, { useEffect, useRef, useState, useCallback } from 'react';
import { Settings2 } from 'lucide-react';

interface IKTarget {
  id: string;
  chain: [string, string];
  x: number;
  y: number;
  active: boolean;
  supportState?: FootSupportState;
  supportAnchorX?: number;
  supportAnchorY?: number;
  supportLoad?: number;
}

/** off: manual only. mirror: L/R arms anti-phase, L/R legs anti-phase. gait: legs anti-phase + contralateral arms (R hand with L foot, L hand with R foot). */
type IkOscillationMode = 'off' | 'mirror' | 'gait';
type IkIntentMode = 'predictable' | 'biomechanical' | 'expressive';
type FootSupportState = 'planted' | 'floating' | 'transitioning';
type FootId = 'footL' | 'footR';

const IK_CHAIN_BONES = new Set([
  'bicepL', 'forearmL', 'bicepR', 'forearmR',
  'thighL', 'shinL', 'thighR', 'shinR',
  'spine', 'pelvis', 'neck', 'head',
  'ribL', 'ribR', 'hipL', 'hipR'
]);

type PinMode = 'navel' | 'ground' | 'footL' | 'footR' | 'handL' | 'handR' | 'head' | 'spine' | 'pelvis';

interface PhysicsParams {
  fluidity: number;
  groundWeight: number;
  ikIntent: IkIntentMode;
  pinMode: PinMode;
  ikEnabled: boolean;
  oscillationMode: IkOscillationMode;
  oscillationHz: number;
  oscillationHandAmp: number;
  oscillationFootAmp: number;
  showMesh: boolean;
  showBones: boolean;
}

interface Vertex {
  id: number;
  x: number; // Bind pose X
  y: number; // Bind pose Y
  weights: { bone: string; weight: number }[];
}

interface JointState {
  angle: number;
  target: number;
  x?: number;
  y?: number;
  targetX?: number;
  targetY?: number;
}

/** Max | (spine+upper) − (pelvis+lower) | — tight by default so chest and hip stacks stay welded. */
const MAX_TRUNK_STACK_SHEAR_DEG = 10;
const NAVEL_ROOT_PULL_RATIO = 0.05;
const NAVEL_MAX_SWIVEL_DEG = 24;
const NAVEL_MAX_ROTATION_STEP_DEG = 6;

const POSE_OFFSETS: Record<string, number> = {
  handL: 90,
  handR: -90,
  bicepL: -8,
  forearmL: -8,
  bicepR: 8,
  forearmR: 8,
  thighL: 15,
  thighR: -15,
  shinL: 7,
  shinR: -7
};

const CONSTRAINTS: Record<string, [number, number]> = {
  root: [-180, 180],
  spine: [-180, 180],
  pelvis: [-180, 180],
  neck: [-45, 45],
  head: [-60, 60],
  ribL: [-50, 0],
  ribR: [-50, 0],
  hipL: [-55, 0],
  hipR: [-55, 0],
  bicepL: [-180, 180],
  bicepR: [-180, 180],
  forearmL: [-180, 180],
  forearmR: [-180, 180],
  handL: [-180, 180],
  handR: [-180, 180],
  thighL: [-180, 180],
  thighR: [-180, 180],
  shinL: [-180, 180],
  shinR: [-180, 180],
  footL: [-180, 180],
  footR: [-180, 180]
};

function clamp01(value: number) {
  return Math.max(0, Math.min(1, value));
}

function clampIkTarget(id: string, x: number, y: number): { x: number; y: number } {
  return { x, y };
}

/** Sole height in SVG space from foot group bbox (used by animation loop; no React state). */
function getFootY(svg: SVGSVGElement, footId: string): number | null {
  const el = document.getElementById(footId) as unknown as SVGGraphicsElement | null;
  if (!el) return null;
  const ctm = el.getScreenCTM();
  const svgCTM = svg.getScreenCTM();
  if (!ctm || !svgCTM) return null;
  const inv = svgCTM.inverse();
  let bbox: DOMRect;
  try {
    bbox = el.getBBox();
  } catch {
    return null;
  }
  if (bbox.width <= 0 && bbox.height <= 0) return null;
  let maxY = -Infinity;
  for (const x of [bbox.x, bbox.x + bbox.width * 0.5, bbox.x + bbox.width]) {
    const pt = svg.createSVGPoint();
    pt.x = x;
    pt.y = bbox.y + bbox.height;
    const svgPt = pt.matrixTransform(ctm).matrixTransform(inv);
    if (svgPt.y > maxY) maxY = svgPt.y;
  }
  return Number.isFinite(maxY) ? maxY : null;
}

function computeGroundY(svg: SVGSVGElement): number {
  const fallback = 620;
  return Math.max(getFootY(svg, 'g-foot-l') ?? fallback, getFootY(svg, 'g-foot-r') ?? fallback);
}

type IkRest = Record<'handL' | 'handR' | 'footL' | 'footR', { x: number; y: number }>;

interface IkIntentProfile {
  navelSwivel: number;
  pelvisLift: number;
  spineLean: number;
  upperBalance: number;
  headReach: number;
  legComp: number;
  footPlantThreshold: number;
  footReleaseThreshold: number;
  footSwing: number;
  footLift: number;
  groundRipple: number;
  groundSpring: number;
  groundDamping: number;
}

function normalizeAngle180(a: number): number {
  let v = a;
  while (v > 180) v -= 360;
  while (v < -180) v += 360;
  return v;
}

/**
 * Welds spine-stack vs pelvis-stack: keeps spine and pelvis aligned so the trunk/waist
 * does not splay. Correction is applied to spine/pelvis.
 */
function applyTrunkStackCohesion(
  state: Record<string, JointState>,
  jc: Record<string, [number, number]>
) {
  const s = state.spine.angle;
  const p = state.pelvis.angle;
  const shear = normalizeAngle180(s - p);
  if (Math.abs(shear) <= MAX_TRUNK_STACK_SHEAR_DEG) return;

  const targetShear = Math.sign(shear) * MAX_TRUNK_STACK_SHEAR_DEG;
  const correction = shear - targetShear;
  const half = correction / 2;

  state.spine.angle -= half;
  state.pelvis.angle += half;
  state.spine.target -= half;
  state.pelvis.target += half;

  const clampKey = (key: 'spine' | 'pelvis') => {
    const [lo, hi] = jc[key];
    state[key].angle = Math.max(lo, Math.min(hi, state[key].angle));
    state[key].target = Math.max(lo, Math.min(hi, state[key].target));
  };
  clampKey('spine');
  clampKey('pelvis');
}

function clampToJoint(key: string, value: number, jc: Record<string, [number, number]>) {
  const range = jc[key];
  if (!range) return value;
  return Math.max(range[0], Math.min(range[1], value));
}

function pointFrom(origin: { x: number; y: number }, angleDeg: number, length: number) {
  const rad = angleDeg * Math.PI / 180;
  return { x: origin.x + Math.cos(rad) * length, y: origin.y + Math.sin(rad) * length };
}

function angleBetween(a: { x: number; y: number }, b: { x: number; y: number }) {
  return Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI;
}

function getIkIntentProfile(intent: IkIntentMode): IkIntentProfile {
  if (intent === 'expressive') {
    return { navelSwivel: 0.26, pelvisLift: 0.84, spineLean: 0.56, upperBalance: 0.54, headReach: 0.6, legComp: 0.68, footPlantThreshold: 0.43, footReleaseThreshold: 0.18, footSwing: 1.18, footLift: 1.2, groundRipple: 1.15, groundSpring: 0.11, groundDamping: 0.88 };
  }
  if (intent === 'biomechanical') {
    return { navelSwivel: 0.12, pelvisLift: 0.62, spineLean: 0.34, upperBalance: 0.3, headReach: 0.42, legComp: 0.44, footPlantThreshold: 0.54, footReleaseThreshold: 0.26, footSwing: 0.84, footLift: 0.78, groundRipple: 0.82, groundSpring: 0.075, groundDamping: 0.9 };
  }
  return { navelSwivel: 0.16, pelvisLift: 0.7, spineLean: 0.42, upperBalance: 0.38, headReach: 0.5, legComp: 0.54, footPlantThreshold: 0.48, footReleaseThreshold: 0.22, footSwing: 1.0, footLift: 1.0, groundRipple: 1.0, groundSpring: 0.09, groundDamping: 0.89 };
}

function resolveFootSupportState(
  footId: FootId,
  current: IKTarget,
  other: IKTarget,
  prev: { state: FootSupportState; anchorX: number; anchorY: number; load: number },
  phys: PhysicsParams,
  groundY: number,
  intentProfile: IkIntentProfile,
  isDraggingFoot: boolean
) {
  const x = current.x;
  const y = current.y;
  const distToGround = Math.abs(y - groundY);
  const distToOther = Math.hypot(x - other.x, y - other.y);
  const plantedScore = Math.max(0, 1 - distToGround / (46 + intentProfile.footPlantThreshold * 20));
  const releaseScore = Math.max(0, 1 - distToGround / (28 + intentProfile.footReleaseThreshold * 18));
  let state: FootSupportState = prev.state;
  if (isDraggingFoot) {
    state = distToGround < 34 ? 'transitioning' : 'floating';
  } else if (state === 'planted') {
    state = releaseScore > 0.2 ? 'planted' : 'transitioning';
  } else if (plantedScore > 0.55) {
    state = 'planted';
  } else if (plantedScore > 0.22 || distToOther < 75) {
    state = 'transitioning';
  } else {
    state = 'floating';
  }
  const load = clamp01(state === 'planted' ? 1 : state === 'transitioning' ? plantedScore : 0);
  const anchorX = state === 'planted' ? x : state === 'transitioning' ? prev.anchorX * load + x * (1 - load) : x;
  const anchorY = state === 'planted' ? groundY : state === 'transitioning' ? prev.anchorY * load + y * (1 - load) : y;
  return { state, anchorX, anchorY, load };
}

const SOCKETS = {
  bicepL: { x: -94, y: -121.5 },
  bicepR: { x: 94, y: -121.5 },
  thighL: { x: -45.8, y: 60.8 },
  thighR: { x: 45.8, y: 60.8 },
  ribL: { x: 0, y: 0 },
  ribR: { x: 0, y: 0 },
  hipL: { x: 0, y: 0 },
  hipR: { x: 0, y: 0 }
};

const JOINTS = {
  elbowL: { x: -28, y: 153.5 },
  elbowR: { x: 28, y: 153.5 },
  wristL: { x: -18, y: 138 },
  wristR: { x: 18, y: 138 },
  kneeL: { x: -22.2, y: 149.2 },
  kneeR: { x: 22.2, y: 149.2 },
  ankleL: { x: -14, y: 140 },
  ankleR: { x: 14, y: 140 }
};

const SURFACE_IK_TARGETS: Record<string, string> = {
  'g-root': 'navel',
  'g-spine': 'spine',
  'g-pelvis': 'pelvis',
  'g-neck': 'head',
  'g-head': 'head',
  'g-rib-l': 'spine',
  'g-rib-r': 'spine',
  'g-hip-l': 'navel',
  'g-hip-r': 'navel',
  'g-bicep-l': 'handL',
  'g-bicep-r': 'handR',
  'g-forearm-l': 'handL',
  'g-forearm-r': 'handR',
  'g-hand-l': 'handL',
  'g-hand-r': 'handR',
  'g-thigh-l': 'footL',
  'g-thigh-r': 'footR',
  'g-shin-l': 'footL',
  'g-shin-r': 'footR',
  'g-foot-l': 'footL',
  'g-foot-r': 'footR'
};

const BONE_LENGTHS: Record<string, number> = {
  bicepL: 156,
  bicepR: 156,
  forearmL: 139,
  forearmR: 139,
  thighL: 151,
  thighR: 151,
  shinL: 141,
  shinR: 141,
  pelvis: 80,
  spine: 120,
  neck: 30,
  head: 70
};

// Initial mesh vertices (simplified outline)
// These are now defined relative to the root (navel at 0,0) in bind pose
const INITIAL_MESH: Vertex[] = [
  // Head
  { id: 0, x: 0, y: -230, weights: [{ bone: 'head', weight: 1.0 }] },
  { id: 1, x: -33.5, y: -220, weights: [{ bone: 'head', weight: 1.0 }] },
  { id: 2, x: 33.5, y: -220, weights: [{ bone: 'head', weight: 1.0 }] },
  // Neck
  { id: 3, x: -8, y: -135, weights: [{ bone: 'neck', weight: 0.8 }, { bone: 'head', weight: 0.2 }] },
  { id: 4, x: 8, y: -135, weights: [{ bone: 'neck', weight: 0.8 }, { bone: 'head', weight: 0.2 }] },
  // Torso
  { id: 5, x: -60, y: -120, weights: [{ bone: 'ribL', weight: 0.9 }, { bone: 'spine', weight: 0.1 }] },
  { id: 6, x: 60, y: -120, weights: [{ bone: 'ribR', weight: 0.9 }, { bone: 'spine', weight: 0.1 }] },
  { id: 7, x: -45, y: 0, weights: [{ bone: 'spine', weight: 1.0 }] },
  { id: 8, x: 45, y: 0, weights: [{ bone: 'spine', weight: 1.0 }] },
  { id: 9, x: -45, y: 80, weights: [{ bone: 'pelvis', weight: 0.9 }, { bone: 'spine', weight: 0.1 }] },
  { id: 10, x: 45, y: 80, weights: [{ bone: 'pelvis', weight: 0.9 }, { bone: 'spine', weight: 0.1 }] },
  { id: 11, x: 0, y: 120, weights: [{ bone: 'pelvis', weight: 1.0 }] },
  // Left Arm
  { id: 12, x: -90, y: -120, weights: [{ bone: 'bicepL', weight: 1.0 }] },
  { id: 13, x: -210, y: -120, weights: [{ bone: 'bicepL', weight: 0.5 }, { bone: 'forearmL', weight: 0.5 }] },
  { id: 14, x: -320, y: -120, weights: [{ bone: 'forearmL', weight: 1.0 }] },
  { id: 15, x: -334, y: -62, weights: [{ bone: 'handL', weight: 1.0 }] },
  // Right Arm
  { id: 16, x: 90, y: -120, weights: [{ bone: 'bicepR', weight: 1.0 }] },
  { id: 17, x: 210, y: -120, weights: [{ bone: 'bicepR', weight: 0.5 }, { bone: 'forearmR', weight: 0.5 }] },
  { id: 18, x: 320, y: -120, weights: [{ bone: 'forearmR', weight: 1.0 }] },
  { id: 19, x: 334, y: -62, weights: [{ bone: 'handR', weight: 1.0 }] },
  // Left Leg
  { id: 20, x: -45, y: 80, weights: [{ bone: 'thighL', weight: 1.0 }] },
  { id: 21, x: -45, y: 220, weights: [{ bone: 'thighL', weight: 0.5 }, { bone: 'shinL', weight: 0.5 }] },
  { id: 22, x: -45, y: 350, weights: [{ bone: 'shinL', weight: 1.0 }] },
  { id: 23, x: -45, y: 390, weights: [{ bone: 'footL', weight: 1.0 }] },
  // Right Leg
  { id: 24, x: 45, y: 80, weights: [{ bone: 'thighR', weight: 1.0 }] },
  { id: 25, x: 45, y: 220, weights: [{ bone: 'thighR', weight: 0.5 }, { bone: 'shinR', weight: 0.5 }] },
  { id: 26, x: 45, y: 350, weights: [{ bone: 'shinR', weight: 1.0 }] },
  { id: 27, x: 45, y: 390, weights: [{ bone: 'footR', weight: 1.0 }] },
];

const DRAG_CONFIG: Record<string, { key: string; sign: number }> = {
  "g-root": { key: "root", sign: 1 },
  "g-spine": { key: "spine", sign: 1 },
  "g-pelvis": { key: "pelvis", sign: 1 },
  "g-neck": { key: "neck", sign: 1 },
  "g-head": { key: "head", sign: 1 },
  "g-rib-l": { key: "ribL", sign: -1 },
  "g-rib-r": { key: "ribR", sign: 1 },
  "g-hip-l": { key: "hipL", sign: 1 },
  "g-hip-r": { key: "hipR", sign: -1 },
  "g-bicep-l": { key: "bicepL", sign: 1 },
  "g-bicep-r": { key: "bicepR", sign: 1 },
  "g-forearm-l": { key: "forearmL", sign: 1 },
  "g-forearm-r": { key: "forearmR", sign: 1 },
  "g-hand-l": { key: "handL", sign: 1 },
  "g-hand-r": { key: "handR", sign: 1 },
  "g-thigh-l": { key: "thighL", sign: 1 },
  "g-thigh-r": { key: "thighR", sign: 1 },
  "g-shin-l": { key: "shinL", sign: 1 },
  "g-shin-r": { key: "shinR", sign: 1 },
  "g-foot-l": { key: "footL", sign: 1 },
  "g-foot-r": { key: "footR", sign: 1 },
  "g-elbow-l": { key: "elbowL", sign: 1 },
  "g-elbow-r": { key: "elbowR", sign: 1 },
  "g-knee-l": { key: "kneeL", sign: 1 },
  "g-knee-r": { key: "kneeR", sign: 1 },
  "g-shoulder-l": { key: "shoulderL", sign: 1 },
  "g-shoulder-r": { key: "shoulderR", sign: 1 },
  "g-hip-socket-l": { key: "hipSocketL", sign: 1 },
  "g-hip-socket-r": { key: "hipSocketR", sign: 1 }
};

const Skeleton = React.memo(({ prefix, isGhost, handlePointerDown }: { prefix: string, isGhost: boolean, handlePointerDown: (e: React.PointerEvent, id: string) => void }) => {
  const opacity = isGhost ? 0.25 : 1;
  const pointerEvents = isGhost ? 'none' : 'auto';
  const surfaceDown = (targetId: string) => (!isGhost ? (e: React.PointerEvent) => {
    e.stopPropagation();
    handlePointerDown(e, `surface:${targetId}`);
  } : undefined);
  
  return (
    <g id={`${prefix}-root-frame`} style={{ opacity, pointerEvents }}>
      <g id={`${prefix}-spine-stack`}>
        <g id={`${prefix}-spine`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-spine') : undefined}>
          <polygon className={isGhost ? "ghost-fill" : "core-fill"} points="-33.5,-150 33.5,-150 0,0" onPointerDown={surfaceDown('g-spine')}></polygon>
          {!isGhost && (
            <>
              <circle className="joint-ghost-core" cx="0" cy="-123.1" r="26.8"></circle>
              <circle className="joint-solid-core" cx="0" cy="-123.1" r="5"></circle>
              <text className="bone-label core" x="12" y="-126">v</text>
              <text className="bone-label core" x="0" y="-72" textAnchor="middle">spine</text>
            </>
          )}
        </g>

        <g id={`${prefix}-neck`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-neck') : undefined}>
          <polygon className={isGhost ? "ghost-fill" : "core-fill"} points="0,-77 -8.375,-38 0,0 8.375,-38" onPointerDown={surfaceDown('g-neck')}></polygon>
          {!isGhost && (
            <>
              <circle className="joint-ghost-core" cx="0" cy="-77" r="8"></circle>
              <circle className="joint-solid-core" cx="0" cy="-77" r="4"></circle>
              <text className="bone-label core" x="12" y="-79">chin</text>
              <text className="bone-label core" x="0" y="-37" textAnchor="middle">neck</text>
            </>
          )}

          <g id={`${prefix}-head`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-head') : undefined}>
            <polygon className={isGhost ? "ghost-fill" : "core-fill"} points="-33.5,-75.9 33.5,-75.9 0,0" onPointerDown={surfaceDown('g-head')}></polygon>
            {!isGhost && (
              <>
                <circle className="joint-ghost-core" cx="0" cy="-75.9" r="10"></circle>
                <circle className="joint-solid-core" cx="0" cy="-75.9" r="4"></circle>
                <text className="bone-label core" x="13" y="-78">crown</text>
                <text className="bone-label core" x="0" y="-45" textAnchor="middle">head</text>
              </>
            )}
          </g>
        </g>

        <g id={`${prefix}-rib-l`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-rib-l') : undefined}>
          <polygon className={isGhost ? "ghost-fill" : "left-fill"} points="0,0 -33.5,-150 -94,-121.5" onPointerDown={surfaceDown('g-rib-l')}></polygon>
          {!isGhost && (
            <>
              <circle id={`${prefix}-shoulder-l`} className="joint-ghost-left" cx="-94" cy="-121.5" r="18"></circle>
              <circle className="joint-solid-left" cx="-94" cy="-121.5" r="6"></circle>
              <circle className="socket-dot-left" cx="-94" cy="-121.5" r="2.8"></circle>
              <text className="bone-label left" x="-104" y="-130" textAnchor="end">shoulder</text>
              <text className="bone-label left" x="-60" y="-62" textAnchor="middle">rib L</text>
            </>
          )}

          <g id={`${prefix}-bicep-l`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-bicep-l') : undefined}>
            <path className={isGhost ? "ghost-fill" : "left-fill"} d="M8,2 A18,18 0 0,0 -8,-2 L-28,153.5 Z" onPointerDown={surfaceDown('g-bicep-l')}></path>
            {!isGhost && (
              <>
                <circle id={`${prefix}-elbow-l`} className="joint-ghost-left" cx="-28" cy="153.5" r="18"></circle>
                <circle className="joint-solid-left" cx="-28" cy="153.5" r="5"></circle>
                <text className="bone-label left" x="-40" y="160" textAnchor="end">elbow</text>
                <text className="bone-label left" x="-16" y="96" textAnchor="end">bicep L</text>
              </>
            )}

            <g id={`${prefix}-forearm-l`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-forearm-l') : undefined}>
              <path className={isGhost ? "ghost-fill" : "left-fill"} d="M7,2 A14,14 0 0,0 -7,-2 L-18,138 Z" onPointerDown={surfaceDown('g-forearm-l')}></path>
              {!isGhost && (
                <>
                  <circle className="joint-ghost-left" cx="-18" cy="138" r="13"></circle>
                  <circle className="joint-solid-left" cx="-18" cy="138" r="5"></circle>
                  <text className="bone-label left" x="-30" y="144" textAnchor="end">wrist</text>
                  <text className="bone-label left" x="-14" y="88" textAnchor="end">forearm L</text>
                </>
              )}

              <g id={`${prefix}-hand-l`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-hand-l') : undefined}>
                <path className={isGhost ? "ghost-fill" : "left-fill"} d="M5,1 A9,9 0 0,0 -5,-1 C-10,16 -12,38 -14,58 C-10,42 -4,20 5,1 Z" onPointerDown={surfaceDown('g-hand-l')}></path>
                {!isGhost && (
                  <>
                    <circle className="joint-ghost-left" cx="-14" cy="58" r="7"></circle>
                    <circle className="joint-solid-left" cx="-14" cy="58" r="3.5"></circle>
                    <text className="bone-label left" x="-24" y="64" textAnchor="end">finger</text>
                    <text className="bone-label left" x="-10" y="38" textAnchor="end">hand L</text>
                  </>
                )}
              </g>
            </g>
          </g>
        </g>

        <g id={`${prefix}-rib-r`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-rib-r') : undefined}>
          <polygon className={isGhost ? "ghost-fill" : "right-fill"} points="0,0 33.5,-150 94,-121.5" onPointerDown={surfaceDown('g-rib-r')}></polygon>
          {!isGhost && (
            <>
              <circle id={`${prefix}-shoulder-r`} className="joint-ghost-right" cx="94" cy="-121.5" r="18"></circle>
              <circle className="joint-solid-right" cx="94" cy="-121.5" r="6"></circle>
              <circle className="socket-dot-right" cx="94" cy="-121.5" r="2.8"></circle>
              <text className="bone-label right" x="108" y="-130">shoulder</text>
              <text className="bone-label right" x="60" y="-62" textAnchor="middle">rib R</text>
            </>
          )}

          <g id={`${prefix}-bicep-r`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-bicep-r') : undefined}>
            <path className={isGhost ? "ghost-fill" : "right-fill"} d="M-8,2 A18,18 0 0,1 8,-2 L28,153.5 Z" onPointerDown={surfaceDown('g-bicep-r')}></path>
            {!isGhost && (
              <>
                <circle id={`${prefix}-elbow-r`} className="joint-ghost-right" cx="28" cy="153.5" r="18"></circle>
                <circle className="joint-solid-right" cx="28" cy="153.5" r="5"></circle>
                <text className="bone-label right" x="40" y="160">elbow</text>
                <text className="bone-label right" x="16" y="96">bicep R</text>
              </>
            )}

            <g id={`${prefix}-forearm-r`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-forearm-r') : undefined}>
              <path className={isGhost ? "ghost-fill" : "right-fill"} d="M-7,2 A14,14 0 0,1 7,-2 L18,138 Z" onPointerDown={surfaceDown('g-forearm-r')}></path>
              {!isGhost && (
                <>
                  <circle className="joint-ghost-right" cx="18" cy="138" r="13"></circle>
                  <circle className="joint-solid-right" cx="18" cy="138" r="5"></circle>
                  <text className="bone-label right" x="30" y="144">wrist</text>
                  <text className="bone-label right" x="14" y="88">forearm R</text>
                </>
              )}

              <g id={`${prefix}-hand-r`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-hand-r') : undefined}>
                <path className={isGhost ? "ghost-fill" : "right-fill"} d="M-5,1 A9,9 0 0,1 5,-1 C10,16 12,38 14,58 C10,42 4,20 -5,1 Z" onPointerDown={surfaceDown('g-hand-r')}></path>
                {!isGhost && (
                  <>
                    <circle className="joint-ghost-right" cx="14" cy="58" r="7"></circle>
                    <circle className="joint-solid-right" cx="14" cy="58" r="3.5"></circle>
                    <text className="bone-label right" x="24" y="64">finger</text>
                    <text className="bone-label right" x="10" y="38">hand R</text>
                  </>
                )}
              </g>
            </g>
          </g>
        </g>
      </g>

      <g id={`${prefix}-pelvis-stack`}>
        <g id={`${prefix}-pelvis`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-pelvis') : undefined}>
          <polygon className={isGhost ? "ghost-fill" : "core-fill"} points="0,0 -33.5,100 33.5,100" onPointerDown={surfaceDown('g-pelvis')}></polygon>
          {!isGhost && (
            <>
              <circle className="joint-ghost-core" cx="0" cy="75.9" r="24.1"></circle>
              <circle className="joint-solid-core" cx="0" cy="75.9" r="5"></circle>
              <text className="bone-label core" x="11" y="73">groin</text>
              <text className="bone-label core" x="0" y="93" textAnchor="middle">pelvis</text>
            </>
          )}
        </g>

        <g id={`${prefix}-hip-l`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-hip-l') : undefined}>
          <polygon className={isGhost ? "ghost-fill" : "left-fill"} points="0,0 -33.5,100 -87,60" onPointerDown={surfaceDown('g-hip-l')}></polygon>
          {!isGhost && (
            <>
              <circle id={`${prefix}-hip-socket-l`} className="joint-ghost-left" cx="-45.8" cy="60.8" r="24.1"></circle>
              <circle className="joint-solid-left" cx="-45.8" cy="60.8" r="5"></circle>
              <circle className="socket-dot-left" cx="-45.8" cy="60.8" r="2.8"></circle>
              <text className="bone-label left" x="-45.8" y="49" textAnchor="middle">socket</text>
              <text className="bone-label left" x="-56" y="92" textAnchor="middle">hip L</text>
            </>
          )}

          <g id={`${prefix}-thigh-l`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-thigh-l') : undefined}>
            <path className={isGhost ? "ghost-fill" : "left-fill"} d="M10,2 A24,24 0 0,0 -10,-2 L-22.2,149.2 Z" onPointerDown={surfaceDown('g-thigh-l')}></path>
            {!isGhost && (
              <>
                <circle id={`${prefix}-knee-l`} className="joint-ghost-left" cx="-22.2" cy="149.2" r="20"></circle>
                <circle className="joint-solid-left" cx="-22.2" cy="149.2" r="5"></circle>
                <text className="bone-label left" x="-42" y="154" textAnchor="end">knee</text>
                <text className="bone-label left" x="-20" y="87" textAnchor="end">thigh L</text>
              </>
            )}

            <g id={`${prefix}-shin-l`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-shin-l') : undefined}>
              <path className={isGhost ? "ghost-fill" : "left-fill"} d="M8,2 A16,16 0 0,0 -8,-2 L-14,140 Z" onPointerDown={surfaceDown('g-shin-l')}></path>
              {!isGhost && (
                <>
                  <circle className="joint-ghost-left" cx="-14" cy="140" r="14"></circle>
                  <circle className="joint-solid-left" cx="-14" cy="140" r="5"></circle>
                  <text className="bone-label left" x="-24" y="146" textAnchor="end">ankle</text>
                  <text className="bone-label left" x="-16" y="94" textAnchor="end">shin L</text>
                </>
              )}

              <g id={`${prefix}-foot-l`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-foot-l') : undefined}>
                <path className={isGhost ? "ghost-fill" : "left-fill"} d="M5,-7 A12,12 0 0,0 -3,7 C-14,18 -32,28 -46,34 C-34,24 -18,14 5,-7 Z" onPointerDown={surfaceDown('g-foot-l')}></path>
                {!isGhost && (
                  <>
                    <text className="bone-label left" x="-30" y="22" textAnchor="end">foot L</text>
                  </>
                )}
              </g>
            </g>
          </g>
        </g>

        <g id={`${prefix}-hip-r`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-hip-r') : undefined}>
          <polygon className={isGhost ? "ghost-fill" : "right-fill"} points="0,0 33.5,100 87,60" onPointerDown={surfaceDown('g-hip-r')}></polygon>
          {!isGhost && (
            <>
              <circle id={`${prefix}-hip-socket-r`} className="joint-ghost-right" cx="45.8" cy="60.8" r="24.1"></circle>
              <circle className="joint-solid-right" cx="45.8" cy="60.8" r="5"></circle>
              <circle className="socket-dot-right" cx="45.8" cy="60.8" r="2.8"></circle>
              <text className="bone-label right" x="45.8" y="49" textAnchor="middle">socket</text>
              <text className="bone-label right" x="56" y="92" textAnchor="middle">hip R</text>
            </>
          )}

          <g id={`${prefix}-thigh-r`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-thigh-r') : undefined}>
            <path className={isGhost ? "ghost-fill" : "right-fill"} d="M-10,2 A24,24 0 0,1 10,-2 L22.2,149.2 Z" onPointerDown={surfaceDown('g-thigh-r')}></path>
            {!isGhost && (
              <>
                <circle id={`${prefix}-knee-r`} className="joint-ghost-right" cx="22.2" cy="149.2" r="20"></circle>
                <circle className="joint-solid-right" cx="22.2" cy="149.2" r="5"></circle>
                <text className="bone-label right" x="42" y="154">knee</text>
                <text className="bone-label right" x="20" y="87">thigh R</text>
              </>
            )}

            <g id={`${prefix}-shin-r`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-shin-r') : undefined}>
              <path className={isGhost ? "ghost-fill" : "right-fill"} d="M-8,2 A16,16 0 0,1 8,-2 L14,140 Z" onPointerDown={surfaceDown('g-shin-r')}></path>
              {!isGhost && (
                <>
                  <circle className="joint-ghost-right" cx="14" cy="140" r="14"></circle>
                  <circle className="joint-solid-right" cx="14" cy="140" r="5"></circle>
                  <text className="bone-label right" x="24" y="146">ankle</text>
                  <text className="bone-label right" x="16" y="94">shin R</text>
                </>
              )}

              <g id={`${prefix}-foot-r`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-foot-r') : undefined}>
                <path className={isGhost ? "ghost-fill" : "right-fill"} d="M-5,-7 A12,12 0 0,1 3,7 C14,18 32,28 46,34 C34,24 18,14 -5,-7 Z" onPointerDown={surfaceDown('g-foot-r')}></path>
                {!isGhost && (
                  <>
                    <text className="bone-label right" x="30" y="22">foot R</text>
                  </>
                )}
              </g>
            </g>
          </g>
        </g>
      </g>

      <g id={`${prefix}-root`} className={!isGhost ? "drag-target" : ""} onPointerDown={!isGhost ? (e) => handlePointerDown(e, 'g-root') : undefined}>
        <circle className="joint-solid-core" cx="0" cy="0" r="5"></circle>
        <circle className="root-dot" cx="0" cy="0" r="2.2"></circle>
        {!isGhost && <text className="bone-label core" x="11" y="-6">navel</text>}
      </g>
    </g>
  );
});

export default function App() {
  const [physics, setPhysics] = useState<PhysicsParams>({
    fluidity: 0.3,
    groundWeight: 0.7,
    ikIntent: 'predictable',
    pinMode: 'navel',
    ikEnabled: true,
    oscillationMode: 'off',
    oscillationHz: 0.5,
    oscillationHandAmp: 40,
    oscillationFootAmp: 30,
    showMesh: true,
    showBones: true,
  });

  const [ikTargets, setIkTargets] = useState<Record<string, IKTarget>>({
    handL: { id: 'handL', chain: ['bicepL', 'forearmL'], x: 110, y: 300, active: false },
    handR: { id: 'handR', chain: ['bicepR', 'forearmR'], x: 570, y: 300, active: false },
    footL: { id: 'footL', chain: ['thighL', 'shinL'], x: 295, y: 570, active: false },
    footR: { id: 'footR', chain: ['thighR', 'shinR'], x: 385, y: 570, active: false },
    navel: { id: 'navel', chain: ['root'], x: 340, y: 300, active: false },
    spine: { id: 'spine', chain: ['spine'], x: 340, y: 100, active: false },
    pelvis: { id: 'pelvis', chain: ['pelvis'], x: 340, y: 300, active: false },
    head: { id: 'head', chain: ['spine', 'neck', 'head'], x: 340, y: 20, active: false },
    elbowL: { id: 'elbowL', chain: ['bicepL'], x: 0, y: 0, active: false },
    elbowR: { id: 'elbowR', chain: ['bicepR'], x: 0, y: 0, active: false },
    kneeL: { id: 'kneeL', chain: ['thighL'], x: 0, y: 0, active: false },
    kneeR: { id: 'kneeR', chain: ['thighR'], x: 0, y: 0, active: false },
    shoulderL: { id: 'shoulderL', chain: ['ribL'], x: 0, y: 0, active: false },
    shoulderR: { id: 'shoulderR', chain: ['ribR'], x: 0, y: 0, active: false },
    hipSocketL: { id: 'hipSocketL', chain: ['hipL'], x: 0, y: 0, active: false },
    hipSocketR: { id: 'hipSocketR', chain: ['hipR'], x: 0, y: 0, active: false }
  });
  const ikTargetsRef = useRef(ikTargets);
  useEffect(() => { ikTargetsRef.current = ikTargets; }, [ikTargets]);

  const ikDragIdRef = useRef<string | null>(null);
  const ikGaitDragRestRef = useRef<IkRest | null>(null);
  const poseInputRef = useRef<HTMLInputElement>(null);

  const copyPoseToClipboard = () => {
    if (poseInputRef.current) {
      poseInputRef.current.select();
      document.execCommand('copy');
    }
  };

  const getPos = useCallback((id: string) => {
    const svg = svgRef.current;
    if (!svg) return null;
    const domId = id === 'navel' ? 'g-root' : `g-${id}`;
    const el = document.getElementById(domId) as unknown as SVGGraphicsElement | null;
    if (!el) return null;
    
    // Find the joint circle for precise placement
    const joint = el.querySelector('.joint-solid-core, .joint-solid-left, .joint-solid-right') as SVGCircleElement | null;
    
    const matrix = el.getScreenCTM();
    const svgCTM = svg.getScreenCTM();
    if (!matrix || !svgCTM) return null;
    const inv = svgCTM.inverse();
    
    const pt = svg.createSVGPoint();
    if (joint) {
      pt.x = joint.cx.baseVal.value;
      pt.y = joint.cy.baseVal.value;
    } else {
      try {
        const bbox = el.getBBox();
        pt.x = bbox.x + bbox.width / 2;
        pt.y = bbox.y + bbox.height;
      } catch {
        return null;
      }
    }
    const world = pt.matrixTransform(matrix).matrixTransform(inv);
    return { x: world.x, y: world.y };
  }, []);

  const syncIkTargets = useCallback(() => {
    setIkTargets(prev => {
      const next = { ...prev };
      ['navel', 'handL', 'handR', 'footL', 'footR', 'spine', 'pelvis', 'head', 'elbowL', 'elbowR', 'kneeL', 'kneeR', 'shoulderL', 'shoulderR', 'hipSocketL', 'hipSocketR'].forEach(id => {
        const pos = getPos(id);
        if (pos && !isNaN(pos.x) && !isNaN(pos.y)) {
          next[id] = { ...next[id], x: pos.x, y: pos.y };
        }
      });
      return next;
    });
  }, [getPos]);

  useEffect(() => {
    if (physics.ikEnabled) {
      syncIkTargets();
    }
  }, [physics.ikEnabled, syncIkTargets]);

  const [, setTick] = useState(0);
  const forceUpdate = useCallback(() => setTick(t => t + 1), []);

  const applyPoseData = (dataStr: string) => {
    try {
      const data = JSON.parse(dataStr);
      Object.keys(data).forEach(key => {
        if (jointsRef.current[key]) {
          jointsRef.current[key].target = data[key];
        }
      });
      forceUpdate();
      pushHistory();
    } catch (e) {
      // Silently fail if JSON is incomplete while typing
    }
  };

  const handlePoseKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      applyPoseData(poseInputRef.current?.value || '');
      poseInputRef.current?.blur();
    }
  };

  const [history, setHistory] = useState<{
    physics: PhysicsParams;
    targets: Record<string, number>;
    ikTargets: Record<string, { x: number; y: number }>;
  }[]>([]);
  const [historyIndex, setHistoryIndex] = useState(-1);

  const pushHistory = useCallback(() => {
    const current = {
      physics: { ...physics },
      targets: Object.keys(jointsRef.current).reduce((acc, key) => {
        acc[key] = jointsRef.current[key].target;
        return acc;
      }, {} as Record<string, number>),
      ikTargets: Object.keys(ikTargets).reduce((acc, key) => {
        acc[key] = { x: ikTargets[key].x, y: ikTargets[key].y };
        return acc;
      }, {} as Record<string, { x: number; y: number }>)
    };

    setHistory(prev => {
      const newHistory = prev.slice(0, historyIndex + 1);
      newHistory.push(current);
      if (newHistory.length > 50) newHistory.shift();
      return newHistory;
    });
    setHistoryIndex(prev => Math.min(prev + 1, 49));
  }, [physics, ikTargets, historyIndex]);

  const undo = () => {
    if (historyIndex <= 0) return;
    const prevIndex = historyIndex - 1;
    const state = history[prevIndex];
    
    setPhysics(state.physics);
    setIkTargets(prev => {
      const next = { ...prev };
      Object.keys(state.ikTargets).forEach(key => {
        next[key] = { ...next[key], ...state.ikTargets[key] };
      });
      return next;
    });
    Object.keys(state.targets).forEach(key => {
      jointsRef.current[key].target = state.targets[key];
    });
    forceUpdate();
    setHistoryIndex(prevIndex);
  };

  const redo = () => {
    if (historyIndex >= history.length - 1) return;
    const nextIndex = historyIndex + 1;
    const state = history[nextIndex];
    
    setPhysics(state.physics);
    setIkTargets(prev => {
      const next = { ...prev };
      Object.keys(state.ikTargets).forEach(key => {
        next[key] = { ...next[key], ...state.ikTargets[key] };
      });
      return next;
    });
    Object.keys(state.targets).forEach(key => {
      jointsRef.current[key].target = state.targets[key];
    });
    forceUpdate();
    setHistoryIndex(nextIndex);
  };

  const [jointConstraints, setJointConstraints] = useState<Record<string, [number, number]>>(() => ({
    ...CONSTRAINTS
  }));

  const [showConstraints, setShowConstraints] = useState<Record<string, boolean>>({});
  const [isDragging, setIsDragging] = useState(false);

  const toggleConstraints = (section: string) => {
    setShowConstraints(prev => ({ ...prev, [section]: !prev[section] }));
  };

  const jointsRef = useRef<Record<string, JointState>>(
    Object.keys(jointConstraints).reduce((acc, key) => {
      acc[key] = { angle: 0, target: 0 };
      if (key === 'root') {
        acc[key].x = 340;
        acc[key].y = 300;
        acc[key].targetX = 340;
        acc[key].targetY = 300;
      }
      return acc;
    }, {} as Record<string, JointState>)
  );

  const bindMatrices = useRef<Record<string, DOMMatrix>>({});
  const bindMatricesInv = useRef<Record<string, DOMMatrix>>({});

  const [isBinding, setIsBinding] = useState(true);
  const isBindingRef = useRef(true);
  const [dragState, setDragState] = useState<{ 
    id: string; 
    key: string; 
    sign: number; 
    startAngle: number; 
    startValue: number; 
    type: 'joint' | 'ik';
    startX?: number;
    startY?: number;
    startTargetX?: number;
    startTargetY?: number;
  } | null>(null);
  const dragStateRef = useRef<{ 
    id: string; 
    key: string; 
    sign: number; 
    startAngle: number; 
    startValue: number; 
    type: 'joint' | 'ik';
    startX?: number;
    startY?: number;
    startTargetX?: number;
    startTargetY?: number;
  } | null>(null);
  const dragInputRef = useRef<'pointer' | 'mouse' | null>(null);
  
  // Sync dragState to ref
  useEffect(() => {
    dragStateRef.current = dragState;
  }, [dragState]);
  const svgRef = useRef<SVGSVGElement>(null);
  const meshPathRef = useRef<SVGPathElement>(null);
  const groundLineRef = useRef<SVGLineElement>(null);
  const groundLabelRef = useRef<SVGTextElement>(null);
  const footDynamicsRef = useRef({
    footL: { state: 'floating' as FootSupportState, anchorX: 295, anchorY: 570, load: 0 },
    footR: { state: 'floating' as FootSupportState, anchorX: 385, anchorY: 570, load: 0 }
  });
  const physicsRef = useRef(physics);
  physicsRef.current = physics;
  const jointConstraintsRef = useRef(jointConstraints);
  jointConstraintsRef.current = jointConstraints;
  const isDraggingRef = useRef(false);

  const rotate = (value: number) => `rotate(${value},0,0)`;

  const screenToSVG = useCallback((clientX: number, clientY: number) => {
    if (!svgRef.current) return { x: 0, y: 0 };
    const svg = svgRef.current;
    const pt = svg.createSVGPoint();
    pt.x = clientX;
    pt.y = clientY;
    const svgP = pt.matrixTransform(svg.getScreenCTM()?.inverse());
    return { x: svgP.x, y: svgP.y };
  }, []);

  const solveIK = useCallback((targetId: string, targetX: number, targetY: number) => {
    const t = ikTargetsRef.current[targetId];
    if (!t?.chain) return;

    const state = jointsRef.current;
    const jc = jointConstraintsRef.current;
    const intentProfile = getIkIntentProfile(physicsRef.current.ikIntent);

    if (targetId === 'navel') {
      const dx = targetX - state.root.targetX;
      const dy = targetY - state.root.targetY;
      if (isNaN(dx) || isNaN(dy)) return;

      const rawSwivel = normalizeAngle180(Math.atan2(dy, dx) * 180 / Math.PI - 90);
      const swivel = Math.max(-NAVEL_MAX_SWIVEL_DEG, Math.min(NAVEL_MAX_SWIVEL_DEG, rawSwivel));
      const rootStepX = Math.max(-24, Math.min(24, dx * NAVEL_ROOT_PULL_RATIO));
      const rootStepY = Math.max(-24, Math.min(24, dy * NAVEL_ROOT_PULL_RATIO));
      state.root.targetX += rootStepX;
      state.root.targetY += rootStepY;

      const rootSpin = Math.max(-NAVEL_MAX_ROTATION_STEP_DEG, Math.min(NAVEL_MAX_ROTATION_STEP_DEG, swivel * intentProfile.navelSwivel * 0.25));
      const pelvisSpin = Math.max(-NAVEL_MAX_ROTATION_STEP_DEG, Math.min(NAVEL_MAX_ROTATION_STEP_DEG, swivel * intentProfile.navelSwivel * 0.6));
      const spineSpin = Math.max(-NAVEL_MAX_ROTATION_STEP_DEG, Math.min(NAVEL_MAX_ROTATION_STEP_DEG, swivel * intentProfile.navelSwivel * 0.35));
      state.root.target = clampToJoint('root', state.root.target + rootSpin, jc);
      state.pelvis.target = clampToJoint('pelvis', state.pelvis.target + pelvisSpin, jc);
      state.spine.target = clampToJoint('spine', state.spine.target + spineSpin, jc);
      return;
    }

    // --- PELVIS IK (Root Control) ---
    if (targetId === 'pelvis') {
      const boneKey = t.chain[0]; // 'pelvis'
      const l = BONE_LENGTHS[boneKey];
      
      const dx = targetX - state.root.targetX;
      const dy = targetY - state.root.targetY;
      if (isNaN(dx) || isNaN(dy)) return;

      const angle = Math.atan2(dy, dx) * 180 / Math.PI;
      const bindAngle = 90; // Pelvis points down
      
      // Move root to follow the target (if not pinned specifically)
      const pullFactor = physicsRef.current.pinMode === 'pelvis' ? 0 : 0.5;
      const targetRootX = targetX - Math.cos(angle * Math.PI / 180) * l;
      const targetRootY = targetY - Math.sin(angle * Math.PI / 180) * l;
      
      if (!isNaN(targetRootX) && !isNaN(targetRootY)) {
        state.root.targetX += (targetRootX - state.root.targetX) * pullFactor;
        state.root.targetY += (targetRootY - state.root.targetY) * pullFactor;
      }
      
      const localAngle = normalizeAngle180(angle - bindAngle);
      const [min, max] = jc[boneKey] || [-180, 180];
      state[boneKey].target = Math.max(min, Math.min(max, localAngle));
      return;
    }

    // --- SPINE / TORSO IK ---
    if (targetId === 'spine') {
      const boneKey = t.chain[0]; // 'spine'
      const l = BONE_LENGTHS[boneKey];
      
      const dx = targetX - state.root.targetX;
      const dy = targetY - state.root.targetY;
      if (isNaN(dx) || isNaN(dy)) return;

      const angle = Math.atan2(dy, dx) * 180 / Math.PI;
      const bindAngle = -90; // Spine points up
      
      // Torso IK also pulls the root slightly for a more organic feel
      const pullFactor = physicsRef.current.pinMode === 'spine' ? 0 : 0.3;
      const targetRootX = targetX - Math.cos(angle * Math.PI / 180) * l;
      const targetRootY = targetY - Math.sin(angle * Math.PI / 180) * l;
      
      if (!isNaN(targetRootX) && !isNaN(targetRootY)) {
        state.root.targetX += (targetRootX - state.root.targetX) * pullFactor;
        state.root.targetY += (targetRootY - state.root.targetY) * pullFactor;
      }

      const localAngle = normalizeAngle180(angle - bindAngle);
      const [min, max] = jc[boneKey] || [-180, 180];
      state[boneKey].target = Math.max(min, Math.min(max, localAngle));
      return;
    }

    // --- HEAD IK (3-bone chain: Spine -> Neck -> Head) ---
    if (targetId === 'head' && t.chain.length === 3) {
      const [b1, b2, b3] = t.chain; // spine, neck, head
      const l1 = BONE_LENGTHS[b1];
      const l2 = BONE_LENGTHS[b2];
      const l3 = BONE_LENGTHS[b3];

      // 1. Rotate Spine to point towards target (limited)
      const dx = targetX - state.root.targetX;
      const dy = targetY - state.root.targetY;
      if (isNaN(dx) || isNaN(dy)) return;

      const angleToTarget = Math.atan2(dy, dx) * 180 / Math.PI;
      const spineAngle = normalizeAngle180(angleToTarget + 90);
      const [sMin, sMax] = jc[b1] || [-180, 180];
      state[b1].target = Math.max(sMin, Math.min(sMax, spineAngle));

      // 2. Solve 2-bone IK for Neck and Head relative to Spine end
      const sRad = (state[b1].target - 90) * Math.PI / 180;
      const sEndX = state.root.targetX + Math.cos(sRad) * l1;
      const sEndY = state.root.targetY + Math.sin(sRad) * l1;

      const tDx = targetX - sEndX;
      const tDy = targetY - sEndY;
      const d = Math.max(0.1, Math.hypot(tDx, tDy));
      const maxReach = l2 + l3 - 0.1;
      const c = Math.min(d, maxReach);

      const cosA2 = (c * c - l2 * l2 - l3 * l3) / (2 * l2 * l3);
      const a2 = Math.acos(Math.max(-1, Math.min(1, cosA2))) * 180 / Math.PI;
      const cosA1 = (l2 * l2 + c * c - l3 * l3) / (2 * l2 * c);
      const a1Base = Math.atan2(tDy, tDx) * 180 / Math.PI;
      const a1Offset = Math.acos(Math.max(-1, Math.min(1, cosA1))) * 180 / Math.PI;

      if (isNaN(a2) || isNaN(a1Base) || isNaN(a1Offset)) return;

      const worldA1 = a1Base - a1Offset;
      const parentRot = state[b1].target - 90;
      const finalA1 = normalizeAngle180(worldA1 - parentRot + 90);
      const [nMin, nMax] = jc[b2] || [-180, 180];
      state[b2].target = Math.max(nMin, Math.min(nMax, finalA1));

      const finalA2 = normalizeAngle180(a2);
      const [hMin, hMax] = jc[b3] || [-180, 180];
      state[b3].target = Math.max(hMin, Math.min(hMax, finalA2));
      return;
    }

    const [bone1Key, bone2Key] = t.chain;
    const l1 = BONE_LENGTHS[bone1Key];
    const l2 = bone2Key ? BONE_LENGTHS[bone2Key] : 0;

    const isLimb = bone1Key.startsWith('bicep') || bone1Key.startsWith('thigh') || bone1Key.startsWith('rib') || bone1Key.startsWith('hip');
    const side = isLimb ? (bone1Key.endsWith('L') ? 'l' : 'r') : 'c';
    const isArm = bone1Key.startsWith('bicep') || bone1Key.startsWith('rib');
    
    let socketId = '';
    let socketPos = { x: 0, y: 0 };
    let bindAngle = 0;

    if (isLimb) {
      if (bone1Key.startsWith('rib')) {
        socketId = `g-spine-stack`;
        socketPos = { x: 0, y: 0 };
        bindAngle = side === 'l' ? -127.7 : -52.3;
      } else if (bone1Key.startsWith('hip')) {
        socketId = `g-pelvis-stack`;
        socketPos = { x: 0, y: 0 };
        bindAngle = side === 'l' ? 127 : 53;
      } else {
        socketId = isArm ? `g-rib-${side}` : `g-hip-${side}`;
        socketPos = SOCKETS[bone1Key as keyof typeof SOCKETS];
        const bindAngles = {
          bicepL: 180 + (POSE_OFFSETS.bicepL || 0),
          bicepR: 0 + (POSE_OFFSETS.bicepR || 0),
          thighL: 90 + (POSE_OFFSETS.thighL || 0),
          thighR: 90 + (POSE_OFFSETS.thighR || 0)
        };
        bindAngle = bindAngles[bone1Key as keyof typeof bindAngles] || (90 + (POSE_OFFSETS[bone1Key] || 0));
      }
    } else if (bone1Key === 'pelvis' || bone1Key === 'spine') {
      socketId = 'g-root';
      socketPos = { x: 0, y: 0 };
      bindAngle = bone1Key === 'pelvis' ? 90 : -90;
    } else if (bone1Key === 'neck' || bone1Key === 'head') {
      socketId = 'g-spine';
      socketPos = { x: 0, y: -120 };
      bindAngle = -90;
    }

    const socketNode = document.getElementById(socketId) as unknown as SVGGraphicsElement | null;
    if (!socketNode || !svgRef.current) return;

    const matrix = socketNode.getScreenCTM();
    if (!matrix) return;
    
    const pt = svgRef.current.createSVGPoint();
    pt.x = socketPos.x;
    pt.y = socketPos.y;
    const worldSocket = pt.matrixTransform(matrix);
    
    const svgOrigin = screenToSVG(worldSocket.x, worldSocket.y);
    const dx = targetX - svgOrigin.x;
    const dy = targetY - svgOrigin.y;
    const dist = Math.max(0.1, Math.hypot(dx, dy));

    if (!bone2Key) {
      // 1-bone IK
      const angle = Math.atan2(dy, dx) * 180 / Math.PI;
      const parentRotation = Math.atan2(matrix.b, matrix.a) * 180 / Math.PI;
      const localAngle = normalizeAngle180(angle - parentRotation - bindAngle);
      const [min, max] = jc[bone1Key] || [-180, 180];
      const clamped = Math.max(min, Math.min(max, localAngle));
      
      jointsRef.current[bone1Key].target = clamped;
      jointsRef.current[bone1Key].angle = clamped;
      return;
    }

    // Law of cosines (2-bone IK)
    const a = l1;
    const b = l2;
    // Clamp target to reach
    const maxReach = a + b - 0.5;
    const c = Math.min(dist, maxReach); 

    // Recalculate dx/dy if clamped to keep direction
    let finalDx = dx;
    let finalDy = dy;
    if (dist > maxReach) {
      const ratio = maxReach / dist;
      finalDx = dx * ratio;
      finalDy = dy * ratio;
    }

    const cosAngle2 = (c * c - a * a - b * b) / (2 * a * b);
    const angle2 = Math.acos(Math.max(-1, Math.min(1, cosAngle2))) * 180 / Math.PI;

    const cosAngle1 = (a * a + c * c - b * b) / (2 * a * c);
    const angle1Base = Math.atan2(finalDy, finalDx) * 180 / Math.PI;
    const angle1Offset = Math.acos(Math.max(-1, Math.min(1, cosAngle1))) * 180 / Math.PI;
    
    // Account for parent rotation in world space to get accurate local angle
    const parentRotation = Math.atan2(matrix.b, matrix.a) * 180 / Math.PI;
    const targetWorldAngle = angle1Base - angle1Offset;

    if (isLimb) {
      const torsoKey = side === 'l' ? (bone1Key.startsWith('bicep') ? 'ribL' : 'hipL') : (bone1Key.startsWith('bicep') ? 'ribR' : 'hipR');
      const coreKey = isArm ? 'spine' : 'pelvis';

      const torsoConstraint = jc[torsoKey];
      const coreConstraint = jc[coreKey];

      const torsoFollowFactor = 0.03;
      const coreFollowFactor = 0.11;
      const torsoSign = torsoKey === 'ribL' || torsoKey === 'hipR' ? -1 : 1;

      const diff = targetWorldAngle - bindAngle;

      let torsoTarget = diff * torsoFollowFactor * torsoSign;
      torsoTarget = Math.max(torsoConstraint[0], Math.min(torsoConstraint[1], torsoTarget));
      state[torsoKey].target = torsoTarget;

      let coreTarget = diff * coreFollowFactor;
      coreTarget = Math.max(coreConstraint[0], Math.min(coreConstraint[1], coreTarget));
      state[coreKey].target = coreTarget;
    }

    let angle1 = normalizeAngle180(targetWorldAngle - parentRotation - bindAngle);
    
    // The geometric angle2 is always positive. We apply the sign based on the side,
    // then subtract the pose offset so that the offset pose corresponds to angle = 0.
    const rawAngle2 = angle2 * (side === 'l' ? -1 : 1);
    const finalAngle2 = normalizeAngle180(rawAngle2 - (POSE_OFFSETS[bone2Key] || 0));

    let finalAngle1 = angle1;
    if (jc[bone1Key]) {
      finalAngle1 = Math.max(jc[bone1Key][0], Math.min(jc[bone1Key][1], finalAngle1));
    }

    state[bone1Key].target = finalAngle1;
    if (bone1Key === 'pelvis' && bone2Key === 'spine') {
      let spineAngle = normalizeAngle180(finalAngle1 + finalAngle2 + 180);
      if (jc[bone2Key]) spineAngle = Math.max(jc[bone2Key][0], Math.min(jc[bone2Key][1], spineAngle));
      state[bone2Key].target = spineAngle;
      state[bone2Key].angle = spineAngle;
    } else {
      let bone2Angle = finalAngle2;
      if (jc[bone2Key]) bone2Angle = Math.max(jc[bone2Key][0], Math.min(jc[bone2Key][1], bone2Angle));
      state[bone2Key].target = bone2Angle;
      state[bone2Key].angle = bone2Angle;
    }
    state[bone1Key].angle = finalAngle1;
  }, [screenToSVG]);

  const snapIkTargets = useCallback(() => {
    setIkTargets(prev => {
      const next = { ...prev };
      Object.keys(next).forEach(id => {
        const target = next[id];
        const effectorId = id === 'handL' ? 'g-hand-l' : 
                           id === 'handR' ? 'g-hand-r' :
                           id === 'footL' ? 'g-foot-l' : 
                           id === 'footR' ? 'g-foot-r' :
                           id === 'spine' ? 'g-spine' : 'g-head';
        const effectorOffset = id === 'spine' ? { x: 0, y: -120 } :
                               id === 'head' ? { x: 0, y: -70 } :
                               { x: 0, y: 0 };
        const el = document.getElementById(effectorId) as unknown as SVGGraphicsElement | null;
        if (el && svgRef.current) {
          const ctm = el.getScreenCTM();
          const svgCTM = svgRef.current.getScreenCTM();
          if (ctm && svgCTM) {
            const pt = svgRef.current.createSVGPoint();
            pt.x = effectorOffset.x;
            pt.y = effectorOffset.y; 
            const worldPt = pt.matrixTransform(ctm).matrixTransform(svgCTM.inverse());
            const cl = clampIkTarget(id, worldPt.x, worldPt.y);
            next[id] = { ...target, x: cl.x, y: cl.y };
          }
        }
      });
      return next;
    });
  }, []);

  useEffect(() => {
    if (!isBinding && physics.ikEnabled) {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          syncIkTargets();
        });
      });
    }
  }, [isBinding, physics.ikEnabled, syncIkTargets]);

  useEffect(() => {
    // Capture bind matrices (assuming current pose is bind pose if angles are 0)
    // We'll do this once after the first few frames to ensure DOM is ready
    const timer = setTimeout(() => {
      const matrices: Record<string, DOMMatrix> = {};
      const matricesInv: Record<string, DOMMatrix> = {};
      Object.keys(jointConstraints).forEach(bone => {
        const el = document.getElementById('g-' + bone.toLowerCase()) || document.getElementById(bone);
        if (el && svgRef.current) {
          const ctm = (el as unknown as SVGGraphicsElement).getScreenCTM();
          const svgCTM = svgRef.current.getScreenCTM();
          if (ctm && svgCTM) {
            const m = svgCTM.inverse().multiply(ctm);
            matrices[bone] = m;
            matricesInv[bone] = m.inverse();
          }
        }
      });
      bindMatrices.current = matrices;
      bindMatricesInv.current = matricesInv;
      isBindingRef.current = false;
      setIsBinding(false);
    }, 500);
    return () => clearTimeout(timer);
  }, [jointConstraints]);

  useEffect(() => {
    const dragging = !!dragState;
    setIsDragging(dragging);
    isDraggingRef.current = dragging;
    ikDragIdRef.current = dragState?.type === 'ik' ? dragState.id : null;
  }, [dragState]);


  const rootOffsetRef = useRef({ y: 0 });

  useEffect(() => {
    let animationFrame: number;

    const tick = () => {
      const phys = physicsRef.current;
      const jc = jointConstraintsRef.current;
      const state = jointsRef.current;

      const intentProfile = getIkIntentProfile(phys.ikIntent);
      let frameTargets = ikTargetsRef.current;

      if (phys.ikEnabled) {
        const currentTargets = ikTargetsRef.current;
        const nextTargets: Record<string, IKTarget> = { ...currentTargets };
        const t = performance.now() / 1000;
        const phase = t * Math.PI * 2 * phys.oscillationHz;
        const shouldAnimateFeet = phys.oscillationMode !== 'off' && !isDraggingRef.current;

        if (shouldAnimateFeet) {
          const handAmp = phys.oscillationHandAmp;
          const footAmp = phys.oscillationFootAmp;
          const isGait = phys.oscillationMode === 'gait';
          const lHandPhase = phase;
          const rHandPhase = phase + Math.PI;
          const lFootPhase = isGait ? phase + Math.PI : phase;
          const rFootPhase = isGait ? phase : phase + Math.PI;

          nextTargets.handL = { ...nextTargets.handL, x: 230 + Math.sin(lHandPhase) * handAmp, y: 300 + Math.cos(lHandPhase) * handAmp * 0.2 };
          nextTargets.handR = { ...nextTargets.handR, x: 450 + Math.sin(rHandPhase) * handAmp, y: 300 + Math.cos(rHandPhase) * handAmp * 0.2 };
          nextTargets.footL = { ...nextTargets.footL, x: 295 + Math.sin(lFootPhase) * footAmp, y: 570 + Math.cos(lFootPhase) * footAmp * 0.5 };
          nextTargets.footR = { ...nextTargets.footR, x: 385 + Math.sin(rFootPhase) * footAmp, y: 570 + Math.cos(rFootPhase) * footAmp * 0.5 };
        }

        const groundY = svgRef.current ? computeGroundY(svgRef.current) : 620;
        const prevFoot = footDynamicsRef.current;
        const footLState = resolveFootSupportState('footL', currentTargets.footL, currentTargets.footR, prevFoot.footL, phys, groundY, intentProfile, dragStateRef.current?.id === 'footL');
        const footRState = resolveFootSupportState('footR', currentTargets.footR, currentTargets.footL, prevFoot.footR, phys, groundY, intentProfile, dragStateRef.current?.id === 'footR');
        footDynamicsRef.current = { footL: footLState, footR: footRState };
        nextTargets.footL = { ...nextTargets.footL, supportState: footLState.state, supportAnchorX: footLState.anchorX, supportAnchorY: footLState.anchorY, supportLoad: footLState.load };
        nextTargets.footR = { ...nextTargets.footR, supportState: footRState.state, supportAnchorX: footRState.anchorX, supportAnchorY: footRState.anchorY, supportLoad: footRState.load };

        ikTargetsRef.current = nextTargets;
        setIkTargets(nextTargets);
        frameTargets = nextTargets;

        (Object.values(frameTargets) as IKTarget[]).forEach(target => {
          if (target.active || phys.oscillationMode !== 'off' || target.supportState === 'planted' || target.supportState === 'transitioning') {
            solveIK(target.id, target.x, target.y);
          }
        });
      }

      Object.keys(jc).forEach((key) => {
        const j = state[key];
        const [min, max] = jc[key];
        
        // Kinematic Chase (No overshoot)
        // If dragging: 1:1 control. If idle: Ease into target.
        const isIkDriven = phys.ikEnabled && IK_CHAIN_BONES.has(key);
        const lerp = (dragStateRef.current?.key === key) ? 1.0 : (isIkDriven ? Math.max(phys.fluidity, 0.55) : phys.fluidity);
        j.angle += (j.target - j.angle) * lerp;
        
        if (key === 'root') {
          j.x = (j.x ?? 340) + ((j.targetX ?? 340) - (j.x ?? 340)) * lerp;
          j.y = (j.y ?? 300) + ((j.targetY ?? 300) - (j.y ?? 300)) * lerp;
        }

        // Hard constraint enforcement
        j.angle = Math.max(min, Math.min(max, j.angle));
      });

      if (!phys.ikEnabled) {
        applyTrunkStackCohesion(state, jc);
      }

      // Final NaN safety check to prevent React warnings on sliders
      Object.keys(state).forEach(key => {
        if (key === 'root') {
          if (isNaN(state.root.targetX)) state.root.targetX = 340;
          if (isNaN(state.root.targetY)) state.root.targetY = 300;
          if (isNaN(state.root.target)) state.root.target = 0;
          if (isNaN(state.root.angle)) state.root.angle = 0;
        } else {
          if (isNaN(state[key].target)) state[key].target = 0;
          if (isNaN(state[key].angle)) state[key].angle = 0;
        }
      });

      const svg = svgRef.current;
      if (phys.pinMode === 'ground' && svg) {
        const groundY = 620;
        const yL = getFootY(svg, 'g-foot-l');
        const yR = getFootY(svg, 'g-foot-r');
        const feetY = Math.min(yL ?? groundY, yR ?? groundY);
        const diff = groundY - feetY;
        rootOffsetRef.current.y += (diff - rootOffsetRef.current.y) * 0.8;

        // Ground awareness: Pin feet to ground if they are below it
        ['footL', 'footR'].forEach(id => {
          const target = ikTargetsRef.current[id];
          if (target && target.y > groundY) {
            setIkTargets(prev => ({
              ...prev,
              [id]: { ...prev[id], y: groundY, active: true }
            }));
          }
        });
      } else if (phys.pinMode !== 'navel') {
        const targetId = phys.pinMode;
        const target = ikTargetsRef.current[targetId];
        const svgJoint = getPos(targetId);
        if (target && svgJoint) {
          const dx = target.x - svgJoint.x;
          const dy = target.y - svgJoint.y;
          state.root.targetX += dx * 0.8;
          state.root.targetY += dy * 0.8;
        }
        rootOffsetRef.current.y *= 0.9;
      } else {
        rootOffsetRef.current.y *= 0.9;
      }

      // Apply transforms
      const setT = (id: string, val: string) => {
        const el = document.getElementById(id);
        if (el) el.setAttribute("transform", val);
      };

      const applyRigTransforms = (prefix: string, useTarget: boolean) => {
        const getVal = (key: string) => (useTarget ? state[key].target : state[key].angle) + (isBindingRef.current ? 0 : (POSE_OFFSETS[key] || 0));
        
        const rx = useTarget ? state.root.targetX : state.root.x;
        const ry = (useTarget ? state.root.targetY : state.root.y) + rootOffsetRef.current.y;

        setT(`${prefix}-root-frame`, `translate(${rx}, ${ry}) rotate(${getVal('root')},0,0)`);
        setT(`${prefix}-spine-stack`, rotate(getVal('spine')));
        setT(`${prefix}-pelvis-stack`, rotate(getVal('pelvis')));
        setT(`${prefix}-neck`, `translate(0,-123.1) rotate(${getVal('neck')},0,0)`);
        setT(`${prefix}-head`, `translate(0,-77) rotate(${getVal('head')},0,0)`);
        setT(`${prefix}-rib-l`, rotate(-getVal('ribL')));
        setT(`${prefix}-rib-r`, rotate(getVal('ribR')));
        setT(`${prefix}-hip-l`, rotate(getVal('hipL')));
        setT(`${prefix}-hip-r`, rotate(-getVal('hipR')));
        setT(`${prefix}-bicep-l`, `translate(${SOCKETS.bicepL.x},${SOCKETS.bicepL.y}) rotate(${getVal('bicepL')},0,0)`);
        setT(`${prefix}-bicep-r`, `translate(${SOCKETS.bicepR.x},${SOCKETS.bicepR.y}) rotate(${getVal('bicepR')},0,0)`);
        setT(`${prefix}-forearm-l`, `translate(${JOINTS.elbowL.x},${JOINTS.elbowL.y}) rotate(${getVal('forearmL')},0,0)`);
        setT(`${prefix}-forearm-r`, `translate(${JOINTS.elbowR.x},${JOINTS.elbowR.y}) rotate(${getVal('forearmR')},0,0)`);
        setT(`${prefix}-hand-l`, `translate(${JOINTS.wristL.x},${JOINTS.wristL.y}) rotate(${getVal('handL')},0,0)`);
        setT(`${prefix}-hand-r`, `translate(${JOINTS.wristR.x},${JOINTS.wristR.y}) rotate(${getVal('handR')},0,0)`);
        setT(`${prefix}-thigh-l`, `translate(${SOCKETS.thighL.x},${SOCKETS.thighL.y}) rotate(${getVal('thighL')},0,0)`);
        setT(`${prefix}-thigh-r`, `translate(${SOCKETS.thighR.x},${SOCKETS.thighR.y}) rotate(${getVal('thighR')},0,0)`);
        setT(`${prefix}-shin-l`, `translate(${JOINTS.kneeL.x},${JOINTS.kneeL.y}) rotate(${getVal('shinL')},0,0)`);
        setT(`${prefix}-shin-r`, `translate(${JOINTS.kneeR.x},${JOINTS.kneeR.y}) rotate(${getVal('shinR')},0,0)`);
        setT(`${prefix}-foot-l`, `translate(${JOINTS.ankleL.x},${JOINTS.ankleL.y}) rotate(${getVal('footL')},0,0)`);
        setT(`${prefix}-foot-r`, `translate(${JOINTS.ankleR.x},${JOINTS.ankleR.y}) rotate(${getVal('footR')},0,0)`);
      };

      applyRigTransforms('g', false);
      if (isDraggingRef.current) {
        applyRigTransforms('ghost', true);
      }

      // Update pose data input in real-time
      if (poseInputRef.current && document.activeElement !== poseInputRef.current) {
        const poseObj: Record<string, number> = {};
        Object.keys(state).forEach(key => {
          poseObj[key] = Math.round(state[key].target * 10) / 10;
        });
        poseInputRef.current.value = JSON.stringify(poseObj);
      }

      if (svg) {
        if (phys.showMesh && meshPathRef.current) {
          const svgCTM = svg.getScreenCTM();
          if (svgCTM) {
            const invSvg = svgCTM.inverse();
            const boneTransforms: Record<string, DOMMatrix> = {};
            
            Object.keys(bindMatrices.current).forEach(bone => {
              const el = document.getElementById('g-' + bone.toLowerCase()) || document.getElementById(bone);
              const bindMInv = bindMatricesInv.current[bone];
              if (el && bindMInv) {
                const ctm = (el as unknown as SVGGraphicsElement).getScreenCTM();
                if (ctm) {
                  boneTransforms[bone] = bindMInv.multiply(invSvg.multiply(ctm));
                }
              }
            });

            const pt = svg.createSVGPoint();
            const parts: string[] = [];
            
            INITIAL_MESH.forEach(v => {
              let worldX = 0;
              let worldY = 0;
              let hasWeight = false;
              
              pt.x = v.x + 340;
              pt.y = v.y + 300;

              v.weights.forEach(w => {
                const transform = boneTransforms[w.bone];
                if (transform) {
                  const transformedPt = pt.matrixTransform(transform);
                  worldX += transformedPt.x * w.weight;
                  worldY += transformedPt.y * w.weight;
                  hasWeight = true;
                }
              });
              
              const x = hasWeight ? worldX : v.x + 340;
              const y = hasWeight ? worldY : v.y + 300;
              parts.push(parts.length === 0 ? `M ${x},${y}` : `L ${x},${y}`);
            });
            meshPathRef.current.setAttribute('d', `${parts.join(' ')} Z`);
          }
        }

        const gy = computeGroundY(svg);
        groundLineRef.current?.setAttribute('y1', String(gy));
        groundLineRef.current?.setAttribute('y2', String(gy));
        groundLabelRef.current?.setAttribute('y', String(gy - 5));
      }

      animationFrame = requestAnimationFrame(tick);
    };

    animationFrame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(animationFrame);
  }, []);

  const getPivotClient = useCallback((id: string) => {
    const node = document.getElementById(id) as unknown as SVGGraphicsElement | null;
    if (!node || !svgRef.current) return null;
    const matrix = node.getScreenCTM();
    if (!matrix) return null;
    const point = svgRef.current.createSVGPoint();
    point.x = 0;
    point.y = 0;
    return point.matrixTransform(matrix);
  }, []);

  const pointAngle = (clientX: number, clientY: number, pivot: { x: number; y: number }) => {
    return Math.atan2(clientY - pivot.y, clientX - pivot.x) * 180 / Math.PI;
  };

  const normalizeDelta = (value: number) => {
    let delta = value;
    while (delta > 180) delta -= 360;
    while (delta < -180) delta += 360;
    return delta;
  };

  const handlePointerDown = useCallback((e: React.PointerEvent<SVGElement> | React.MouseEvent<SVGElement>, id: string) => {
    e.stopPropagation();
    if (dragStateRef.current) return;

    const isPointerEvent = 'pointerId' in e;
    if (isPointerEvent) {
      (e.currentTarget as Element).setPointerCapture(e.pointerId);
    }
    dragInputRef.current = isPointerEvent ? 'pointer' : 'mouse';
    
    const pos = screenToSVG(e.clientX, e.clientY);
    if (!pos) return;

    // Handle IK Targets
    const surfaceId = id.startsWith('surface:') ? id.slice('surface:'.length) : id;
    const ikId = SURFACE_IK_TARGETS[surfaceId] ?? (surfaceId.startsWith('g-') ? surfaceId.slice(2).replace(/-([a-z])/g, (g) => g[1].toUpperCase()) : surfaceId);
    if (ikTargets[ikId]) {
      const target = ikTargets[ikId];
      if (ikId === 'footL' || ikId === 'footR') {
        const c = ikTargetsRef.current;
        if (c.handL && c.handR && c.footL && c.footR) {
          ikGaitDragRestRef.current = {
            handL: { x: c.handL.x, y: c.handL.y },
            handR: { x: c.handR.x, y: c.handR.y },
            footL: { x: c.footL.x, y: c.footL.y },
            footR: { x: c.footR.x, y: c.footR.y },
          };
        }
      } else {
        ikGaitDragRestRef.current = null;
      }
      setDragState({
        id: ikId,
        key: ikId,
        sign: 1,
        startAngle: 0,
        startValue: 0,
        type: 'ik',
        startX: pos.x,
        startY: pos.y,
        startTargetX: target.x,
        startTargetY: target.y
      });
      const nextTargets = {
        ...ikTargetsRef.current,
        [ikId]: { ...ikTargetsRef.current[ikId], active: true }
      };
      ikTargetsRef.current = nextTargets;
      setIkTargets(nextTargets);
      setIsDragging(true);
      return;
    }

    // Handle Joints (prefixed with g-)
    const jointId = id.startsWith('g-') ? id.slice(2) : id;
    const config = DRAG_CONFIG[id] || DRAG_CONFIG[`g-${jointId}`];
    
    if (!config) return;
    const pivot = getPivotClient(id.startsWith('g-') ? id : `g-${id}`);
    if (!pivot) return;

    const dx = e.clientX - pivot.x;
    const dy = e.clientY - pivot.y;
    const angle = Math.atan2(dy, dx) * 180 / Math.PI;
    const currentVal = jointsRef.current[config.key].target;

    setDragState({
      id: id.startsWith('g-') ? id : `g-${id}`,
      key: config.key,
      sign: config.sign,
      startAngle: angle,
      startValue: currentVal,
      type: 'joint'
    });
    setIsDragging(true);
  }, [screenToSVG, getPivotClient]);

  const handleMouseDown = useCallback((e: React.MouseEvent<SVGSVGElement>) => {
    const hit = (e.target as Element | null)?.closest?.('[id]') as Element | null;
    const id = hit?.id;
    if (!id || id === 'rig') return;
    handlePointerDown(e as unknown as React.MouseEvent<SVGElement>, id);
  }, [handlePointerDown]);

  useEffect(() => {
    const handleDragMove = (clientX: number, clientY: number) => {
      const currentDrag = dragStateRef.current;
      if (!currentDrag) return;

      if (currentDrag.type === 'ik') {
        const svgPos = screenToSVG(clientX, clientY);
        if (!svgPos) return;
        
        // Clamp visual target to reach
        const target = ikTargetsRef.current[currentDrag.id];
        if (!target) return;
        
        const [bone1Key, bone2Key] = target.chain;
        const l1 = BONE_LENGTHS[bone1Key] || 0;
        const l2 = bone2Key ? (BONE_LENGTHS[bone2Key] || 0) : 0;
        const maxReach = l1 + l2 - 0.5;

        const side = bone1Key.endsWith('L') ? 'l' : 'r';
        const isArm = bone1Key.startsWith('bicep');
        const socketId = isArm ? `g-rib-${side}` : `g-hip-${side}`;
        const socketNode = document.getElementById(socketId) as unknown as SVGGraphicsElement | null;
        
        let finalX = svgPos.x;
        let finalY = svgPos.y;

        if (socketNode && svgRef.current) {
          const matrix = socketNode.getScreenCTM();
          if (matrix) {
            const pt = svgRef.current.createSVGPoint();
            const socketPos = SOCKETS[bone1Key as keyof typeof SOCKETS];
            if (socketPos) {
              pt.x = socketPos.x;
              pt.y = socketPos.y;
              const worldSocket = pt.matrixTransform(matrix);
              const svgOrigin = screenToSVG(worldSocket.x, worldSocket.y);
              
              if (svgOrigin && !isNaN(svgOrigin.x) && !isNaN(svgOrigin.y)) {
                const dx = svgPos.x - svgOrigin.x;
                const dy = svgPos.y - svgOrigin.y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                
                if (dist > maxReach) {
                  const ratio = maxReach / Math.max(0.1, dist);
                  finalX = svgOrigin.x + dx * ratio;
                  finalY = svgOrigin.y + dy * ratio;
                }
              }
            }
          }
        }

        const tid = currentDrag.id as 'handL' | 'handR' | 'footL' | 'footR';
        const hem = clampIkTarget(tid, finalX, finalY);
        finalX = hem.x;
        finalY = hem.y;

        const currentTargets = ikTargetsRef.current;
        const next: Record<string, IKTarget> = {
          ...currentTargets,
          [currentDrag.id]: { ...currentTargets[currentDrag.id], x: finalX, y: finalY },
        };
        if (currentDrag.id === 'footL' || currentDrag.id === 'footR') {
          const r = ikGaitDragRestRef.current;
          if (r && r.footL && r.footR && r.handL && r.handR) {
            if (currentDrag.id === 'footL') {
              const dx = finalX - r.footL.x;
              const dy = finalY - r.footL.y;
              const hr = clampIkTarget('handR', r.handR.x + dx * 0.88, r.handR.y + dy * 0.72);
              next.handR = { ...currentTargets.handR, x: hr.x, y: hr.y };
            } else {
              const dx = finalX - r.footR.x;
              const dy = finalY - r.footR.y;
              const hl = clampIkTarget('handL', r.handL.x + dx * 0.88, r.handL.y + dy * 0.72);
              next.handL = { ...currentTargets.handL, x: hl.x, y: hl.y };
            }
          }
        }
        ikTargetsRef.current = next;
        setIkTargets(next);
        return;
      }

      const pivot = getPivotClient(currentDrag.id);
      if (!pivot) return;
      
      const delta = normalizeDelta(pointAngle(clientX, clientY, pivot) - currentDrag.startAngle);
      const desired = currentDrag.startValue + delta * currentDrag.sign;
      jointsRef.current[currentDrag.key].target = desired;
      // Snap angle immediately during drag to remove "metallic" lag/tension
      jointsRef.current[currentDrag.key].angle = desired;
    };

    const handlePointerMove = (e: PointerEvent) => {
      if (dragInputRef.current !== 'pointer') return;
      handleDragMove(e.clientX, e.clientY);
    };

    const handleMouseMove = (e: MouseEvent) => {
      if (dragInputRef.current !== 'mouse') return;
      handleDragMove(e.clientX, e.clientY);
    };

    const handlePointerUp = () => {
      if (dragInputRef.current !== 'pointer') return;
      if (dragStateRef.current) {
        pushHistory();
      }
      if (dragStateRef.current?.type === 'ik') {
        const nextTargets = {
          ...ikTargetsRef.current,
          [dragStateRef.current.id]: { ...ikTargetsRef.current[dragStateRef.current.id], active: false }
        };
        ikTargetsRef.current = nextTargets;
        setIkTargets(nextTargets);
        ikGaitDragRestRef.current = null;
      }
      setDragState(null);
      setIsDragging(false);
      dragInputRef.current = null;
    };

    const handleMouseUp = () => {
      if (dragInputRef.current !== 'mouse') return;
      if (dragStateRef.current) {
        pushHistory();
      }
      if (dragStateRef.current?.type === 'ik') {
        const nextTargets = {
          ...ikTargetsRef.current,
          [dragStateRef.current.id]: { ...ikTargetsRef.current[dragStateRef.current.id], active: false }
        };
        ikTargetsRef.current = nextTargets;
        setIkTargets(nextTargets);
        ikGaitDragRestRef.current = null;
      }
      setDragState(null);
      setIsDragging(false);
      dragInputRef.current = null;
    };

    window.addEventListener('pointermove', handlePointerMove);
    window.addEventListener('pointerup', handlePointerUp);
    window.addEventListener('mousemove', handleMouseMove);
    window.addEventListener('mouseup', handleMouseUp);
    return () => {
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('pointerup', handlePointerUp);
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
    };
  }, [dragState, getPivotClient, screenToSVG]);

  const handleJointChange = (key: string, value: number) => {
    if (jointsRef.current[key]) {
      jointsRef.current[key].target = value;
      forceUpdate();
      if (physics.ikEnabled) {
        // Sync IK targets to the new FK pose after a frame
        setTimeout(syncIkTargets, 0);
      }
    }
  };

  const resetPose = () => {
    Object.keys(jointConstraints).forEach(key => {
      const j = jointsRef.current[key];
      j.target = 0;
      j.angle = 0;
    });
    // Deactivate all IK targets on reset
    setIkTargets(prev => {
      const next = { ...prev };
      Object.keys(next).forEach(k => {
        next[k] = { ...next[k], active: false };
      });
      return next;
    });
    forceUpdate();
    // Sync IK targets to the clean 0-pose after a short delay
    setTimeout(syncIkTargets, 50);
    pushHistory();
  };

  return (
    <div id="app" className="flex flex-col min-h-screen bg-[#f4eddc] font-mono text-[#191814]">
      <style>{`
        .ghost-fill {
          fill: none;
          stroke: rgba(0, 0, 0, 0.15);
          stroke-width: 1;
          stroke-dasharray: 2 2;
        }
        .drag-target {
          cursor: grab;
        }
      `}</style>
      <main id="stage" className="flex-none h-[58vh] flex items-stretch justify-stretch p-[14px]">
        <svg 
          id="rig" 
          ref={svgRef}
          onMouseDown={handleMouseDown}
          viewBox="0 -110 680 760" 
          className="w-full h-full block touch-none select-none border border-[rgba(25,24,20,0.18)] rounded-[18px] bg-[linear-gradient(180deg,rgba(255,255,255,0.36),rgba(255,255,255,0.08)),rgba(255,252,244,0.68)] shadow-[0_18px_44px_rgba(25,24,20,0.16)]"
        >
          <defs>
            <filter id="blur-filter">
              <feGaussianBlur in="SourceGraphic" stdDeviation="4" />
            </filter>
          </defs>

          {/* Background Decorative Triangles */}
          <g filter="url(#blur-filter)" opacity="0.3" style={{ pointerEvents: 'none' }}>
            <polygon points="100,100 300,50 200,300" fill="none" stroke="#556b2f" strokeWidth="1" strokeDasharray="1 4" />
            <polygon points="500,400 650,200 400,150" fill="none" stroke="#7f77dd" strokeWidth="1" strokeDasharray="1 4" />
            <polygon points="50,500 250,600 150,450" fill="none" stroke="#8b877f" strokeWidth="1" strokeDasharray="1 4" />
            <polygon points="450,50 600,150 550,-50" fill="none" stroke="#556b2f" strokeWidth="1" strokeDasharray="1 4" />
          </g>

          <g style={{ pointerEvents: 'none' }}>
            <line className="grid-line" x1="240" y1="-110" x2="240" y2="670"></line>
            <line className="grid-line" x1="340" y1="-110" x2="340" y2="670"></line>
            <line className="grid-line" x1="440" y1="-110" x2="440" y2="670"></line>
            <line className="grid-line" x1="120" y1="20" x2="560" y2="20"></line>
            <line className="grid-line" x1="120" y1="70" x2="560" y2="70"></line>
            <line className="grid-line" x1="120" y1="170" x2="560" y2="170"></line>
            <line className="grid-line" x1="120" y1="220" x2="560" y2="220"></line>
            <line className="grid-line" x1="120" y1="320" x2="560" y2="320"></line>
            <line className="grid-line" x1="120" y1="420" x2="560" y2="420"></line>
            <line className="grid-line" x1="120" y1="520" x2="560" y2="520"></line>
            <line className="grid-line" x1="120" y1="620" x2="560" y2="620"></line>
            <text className="guide-label" x="116" y="24" textAnchor="end">0</text>
            <text className="guide-label" x="116" y="74" textAnchor="end">0.5u</text>
            <text className="guide-label" x="116" y="174" textAnchor="end">1.5u</text>
            <text className="guide-label" x="116" y="224" textAnchor="end">2.0u</text>
            <text className="guide-label" x="116" y="324" textAnchor="end">3.0u</text>
            <text className="guide-label" x="116" y="424" textAnchor="end">4.0u</text>
            <text className="guide-label" x="116" y="524" textAnchor="end">5.0u</text>
            <text className="guide-label" x="116" y="624" textAnchor="end">6.0u</text>
          </g>

          <line ref={groundLineRef} id="ground-line" x1="0" y1="620" x2="680" y2="620" stroke="rgba(25,24,20,0.55)" strokeWidth="1.2" strokeDasharray="6 5" />
          <text ref={groundLabelRef} id="ground-label" x="8" y="615" fontSize="9" fill="rgba(25,24,20,0.45)" letterSpacing="0.1em">GROUND</text>

          {physics.showMesh && (
            <path
              ref={meshPathRef}
              d="M0,0"
              fill="none"
              stroke="rgba(25,24,20,0.3)"
              strokeWidth="1"
              strokeDasharray="1 3"
              style={{ pointerEvents: 'none' }}
            />
          )}

          {isDragging && <Skeleton prefix="ghost" isGhost={true} handlePointerDown={() => {}} />}
          <Skeleton prefix="g" isGhost={false} handlePointerDown={handlePointerDown} />

          {physics.ikEnabled && (Object.values(ikTargets) as IKTarget[]).map(target => {
            // Find origin for the chain line
            const bone1Key = target.chain[0];
            let originId = '';
            if (bone1Key === 'pelvis' || bone1Key === 'spine') {
              originId = 'g-root';
            } else if (bone1Key === 'neck') {
              originId = 'g-spine';
            } else {
              const side = bone1Key.endsWith('L') ? 'l' : 'r';
              originId = bone1Key.startsWith('bicep') ? `g-rib-${side}` : `g-hip-${side}`;
            }
            const origin = getPivotClient(originId);
            const svgOrigin = origin ? screenToSVG(origin.x, origin.y) : { x: 0, y: 0 };
            
            if (!svgOrigin) return null;

            const isDragging = dragStateRef.current?.id === target.id;
            const maxReach = target.chain.reduce((acc, bone) => acc + (BONE_LENGTHS[bone] || 0), 0);
            const dist = Math.hypot(target.x - svgOrigin.x, target.y - svgOrigin.y);
            const isOutOfReach = dist > maxReach + 5;
            const color = isOutOfReach ? "#ff8800" : (isDragging ? "#00ff88" : "#ff4444");

            return (
              <g 
                key={target.id} 
                id={target.id}
                className="cursor-grab active:cursor-grabbing"
                onPointerDown={(e) => handlePointerDown(e, target.id)}
              >
                {/* Reach limit circle */}
                {isDragging && (
                  <circle 
                    cx={svgOrigin.x} 
                    cy={svgOrigin.y} 
                    r={maxReach} 
                    fill="none" 
                    stroke={color} 
                    strokeWidth="0.5" 
                    strokeDasharray="4 4" 
                    opacity="0.2"
                  />
                )}
                {/* Chain line */}
                <line 
                  x1={svgOrigin.x} 
                  y1={svgOrigin.y} 
                  x2={target.x} 
                  y2={target.y} 
                  stroke={color} 
                  strokeWidth={isDragging ? "1" : "0.5"} 
                  strokeDasharray="1 2" 
                  opacity={isDragging ? "0.6" : "0.3"}
                />
                {/* Hit area */}
                <circle 
                  cx={target.x} 
                  cy={target.y} 
                  r="24" 
                  fill="transparent"
                  className="pointer-events-auto"
                />
                <circle 
                  cx={target.x} 
                  cy={target.y} 
                  r={isDragging ? "14" : "12"} 
                  fill="none" 
                  stroke={color} 
                  strokeWidth={isDragging ? "2" : "1.5"} 
                  strokeDasharray={isOutOfReach ? "2 2" : "3 3"}
                  className={isDragging ? "animate-pulse" : ""}
                />
                <circle 
                  cx={target.x} 
                  cy={target.y} 
                  r={isDragging ? "4" : "3"} 
                  fill={color}
                />
                <text 
                  x={target.x + 15} 
                  y={target.y + 4} 
                  fontSize="9" 
                  fill={color} 
                  className="uppercase tracking-tighter font-bold select-none pointer-events-none"
                  opacity={isDragging ? "1" : "0.6"}
                >
                  {target.id} {isOutOfReach ? "⚠️" : ""}
                </text>
              </g>
            );
          })}
        </svg>
      </main>

      <aside id="panel" className="bg-[#fffcf4eb] p-[10px_14px] border-t border-[rgba(25,24,20,0.18)] overflow-y-auto max-h-[42vh]">
        <div className="flex items-center gap-2 mb-4">
          <div className="flex gap-2">
            <button 
              onClick={undo} 
              disabled={historyIndex <= 0}
              className="px-3 py-1 bg-white border border-[rgba(25,24,20,0.18)] rounded text-[10px] uppercase tracking-wider disabled:opacity-30"
            >
              Undo
            </button>
            <button 
              onClick={redo} 
              disabled={historyIndex >= history.length - 1}
              className="px-3 py-1 bg-white border border-[rgba(25,24,20,0.18)] rounded text-[10px] uppercase tracking-wider disabled:opacity-30"
            >
              Redo
            </button>
          </div>
          
          <div className="flex-1 flex items-center gap-2 ml-4 border-l border-black/10 pl-4">
            <button 
              onClick={copyPoseToClipboard}
              className="px-3 py-1 bg-white border border-[rgba(25,24,20,0.18)] rounded text-[10px] uppercase tracking-wider hover:bg-black/5 transition-colors whitespace-nowrap"
            >
              Copy Pose
            </button>
            <input 
              ref={poseInputRef}
              type="text"
              placeholder="Paste pose data JSON here..."
              className="flex-1 min-w-0 bg-white/50 border border-[rgba(25,24,20,0.18)] rounded px-2 py-1 text-[9px] font-mono focus:outline-none focus:bg-white"
              onChange={(e) => applyPoseData(e.target.value)}
              onKeyDown={handlePoseKeyDown}
              onBlur={() => forceUpdate()}
              onFocus={(e) => e.target.select()}
            />
          </div>
        </div>
        <div id="panel-inner" className="grid grid-cols-2 gap-2 items-start">
          
          <section className="section span2 bg-white/55 p-[6px_8px] border border-[rgba(25,24,20,0.18)] rounded-[10px] col-span-2">
            <h2 className="section-title text-[9px] uppercase tracking-[0.16em] mb-1 text-[rgba(25,24,20,0.5)]">Physics Engine</h2>
            <div className="grid grid-cols-2 gap-4">
              <div className="flex flex-col gap-1">
                <span className="text-[9px] uppercase tracking-wider">Motion Fluidity</span>
                <input type="range" min="0.01" max="1.0" step="0.01" value={physics.fluidity} 
                  onChange={(e) => {
                    setPhysics(p => ({ ...p, fluidity: parseFloat(e.target.value) }));
                  }} 
                  onMouseUp={pushHistory}
                />
                <span className="text-[9px] text-right">{physics.fluidity.toFixed(2)}</span>
              </div>
              <div className="flex flex-col gap-1">
                <span className="text-[9px] uppercase tracking-wider">Ground Weight</span>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.01"
                  value={physics.groundWeight}
                  onChange={(e) => setPhysics(p => ({ ...p, groundWeight: parseFloat(e.target.value) }))}
                  onMouseUp={pushHistory}
                />
                <span className="text-[9px] text-right">{physics.groundWeight.toFixed(2)}</span>
              </div>
              <div className="flex flex-col gap-1">
                <span className="text-[9px] uppercase tracking-wider">Pin Mode</span>
                <select 
                  className="text-[10px] p-1 border border-black/10 rounded bg-transparent"
                  value={physics.pinMode}
                  onChange={(e) => setPhysics(p => ({ ...p, pinMode: e.target.value as PinMode }))}
                >
                  <option value="navel">Navel (Fixed)</option>
                  <option value="ground">Ground (Settles)</option>
                  <option value="footL">Left Foot (Pinned)</option>
                  <option value="footR">Right Foot (Pinned)</option>
                  <option value="handL">Left Hand (Pinned)</option>
                  <option value="handR">Right Hand (Pinned)</option>
                  <option value="head">Head (Pinned)</option>
                  <option value="spine">Torso (Pinned)</option>
                  <option value="pelvis">Pelvis (Pinned)</option>
                </select>
              </div>
            </div>
            <div className="flex flex-wrap gap-4 mt-2 pt-2 border-t border-black/5">
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={physics.ikEnabled} onChange={(e) => setPhysics(p => ({ ...p, ikEnabled: e.target.checked }))} />
                <span className="text-[9px] uppercase tracking-wider">IK Solvers</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={physics.showMesh} onChange={(e) => setPhysics(p => ({ ...p, showMesh: e.target.checked }))} />
                <span className="text-[9px] uppercase tracking-wider">Show Mesh</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={physics.showBones} onChange={(e) => setPhysics(p => ({ ...p, showBones: e.target.checked }))} />
                <span className="text-[9px] uppercase tracking-wider">Show Bones</span>
              </label>
            </div>
            <div className="grid grid-cols-2 gap-4 mt-2 pt-2 border-t border-black/5">
              <div className="flex flex-col gap-1">
                <span className="text-[9px] uppercase tracking-wider">IK Intent</span>
                <select
                  className="text-[10px] p-1 border border-black/10 rounded bg-transparent"
                  value={physics.ikIntent}
                  onChange={(e) => setPhysics(p => ({ ...p, ikIntent: e.target.value as IkIntentMode }))}
                >
                  <option value="predictable">Predictable</option>
                  <option value="biomechanical">Biomechanical</option>
                  <option value="expressive">Expressive</option>
                </select>
              </div>
            </div>
            <div className={`mt-2 pt-2 border-t border-black/5 grid gap-2 ${!physics.ikEnabled ? 'opacity-40 pointer-events-none' : ''}`}>
              <div className="flex flex-col gap-1">
                <span className="text-[9px] uppercase tracking-wider">Oscillation Mode</span>
                <select 
                  className="text-[10px] p-1 border border-black/10 rounded bg-transparent"
                  value={physics.oscillationMode}
                  onChange={(e) => setPhysics(p => ({ ...p, oscillationMode: e.target.value as IkOscillationMode }))}
                >
                  <option value="off">Off (Manual)</option>
                  <option value="mirror">Mirror (Anti-phase)</option>
                  <option value="gait">Gait (Walking)</option>
                </select>
              </div>
              <div className="grid grid-cols-3 gap-3">
                <div className="flex flex-col gap-1">
                  <span className="text-[9px] uppercase tracking-wider">Osc. rate (Hz)</span>
                  <input
                    type="range"
                    min="0.2"
                    max="2.5"
                    step="0.05"
                    value={physics.oscillationHz}
                    onChange={(e) => setPhysics(p => ({ ...p, oscillationHz: parseFloat(e.target.value) }))}
                  />
                  <span className="text-[9px] text-right">{physics.oscillationHz.toFixed(2)}</span>
                </div>
                <div className="flex flex-col gap-1">
                  <span className="text-[9px] uppercase tracking-wider">Hand amp</span>
                  <input
                    type="range"
                    min="8"
                    max="90"
                    step="1"
                    value={physics.oscillationHandAmp}
                    onChange={(e) => setPhysics(p => ({ ...p, oscillationHandAmp: parseInt(e.target.value, 10) }))}
                  />
                  <span className="text-[9px] text-right">{physics.oscillationHandAmp}</span>
                </div>
                <div className="flex flex-col gap-1">
                  <span className="text-[9px] uppercase tracking-wider">Foot amp</span>
                  <input
                    type="range"
                    min="8"
                    max="80"
                    step="1"
                    value={physics.oscillationFootAmp}
                    onChange={(e) => setPhysics(p => ({ ...p, oscillationFootAmp: parseInt(e.target.value, 10) }))}
                  />
                  <span className="text-[9px] text-right">{physics.oscillationFootAmp}</span>
                </div>
              </div>
            </div>
          </section>

          <section className="section bg-white/55 p-[6px_8px] border border-[rgba(25,24,20,0.18)] rounded-[10px]">
            <div className="flex items-center justify-between mb-1">
              <h2 className="section-title text-[9px] uppercase tracking-[0.16em] text-[rgba(25,24,20,0.5)]">Global</h2>
              <button
                type="button"
                onClick={() => toggleConstraints('global')}
                className={`p-0.5 rounded transition-colors ${showConstraints['global'] ? 'bg-black/10 text-black' : 'text-black/30 hover:text-black/60'}`}
                title="Toggle Constraints"
              >
                <Settings2 size={10} />
              </button>
            </div>
            {['root'].map(key => (
              <div key={key} className="mb-1.5 last:mb-0">
                <div className="grid grid-cols-[52px_1fr_34px] items-center gap-1">
                  <span className="text-[9px] uppercase tracking-wider">{key}</span>
                  <input type="range" min={jointConstraints[key][0]} max={jointConstraints[key][1]} value={jointsRef.current[key].target} onChange={(e) => handleJointChange(key, parseInt(e.target.value))} />
                  <span className="text-[9px] text-right">{Math.round(jointsRef.current[key].angle)}</span>
                </div>
                {showConstraints['global'] && (
                  <div className="flex items-center gap-2 ml-[52px] mt-0.5 opacity-60">
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">min</span>
                      <input
                        type="number"
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][0]}
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [parseInt(e.target.value) || 0, prev[key][1]] }))}
                      />
                    </div>
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">max</span>
                      <input
                        type="number"
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][1]}
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [prev[key][0], parseInt(e.target.value) || 0] }))}
                      />
                    </div>
                  </div>
                )}
              </div>
            ))}
          </section>

          <section className="section bg-white/55 p-[6px_8px] border border-[rgba(25,24,20,0.18)] rounded-[10px]">
            <div className="flex items-center justify-between mb-1">
              <h2 className="section-title text-[9px] uppercase tracking-[0.16em] text-[rgba(25,24,20,0.5)]">Core</h2>
              <button 
                onClick={() => toggleConstraints('core')}
                className={`p-0.5 rounded transition-colors ${showConstraints['core'] ? 'bg-black/10 text-black' : 'text-black/30 hover:text-black/60'}`}
                title="Toggle Constraints"
              >
                <Settings2 size={10} />
              </button>
            </div>
            {['spine', 'pelvis', 'neck', 'head'].map(key => (
              <div key={key} className="mb-1.5 last:mb-0">
                <div className="grid grid-cols-[52px_1fr_34px] items-center gap-1">
                  <span className="text-[9px] uppercase tracking-wider">{key}</span>
                  <input type="range" min={jointConstraints[key][0]} max={jointConstraints[key][1]} value={jointsRef.current[key].target} onChange={(e) => handleJointChange(key, parseInt(e.target.value))} />
                  <span className="text-[9px] text-right">{Math.round(jointsRef.current[key].angle)}</span>
                </div>
                {showConstraints['core'] && (
                  <div className="flex items-center gap-2 ml-[52px] mt-0.5 opacity-60">
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">min</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][0]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [parseInt(e.target.value) || 0, prev[key][1]] }))}
                      />
                    </div>
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">max</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][1]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [prev[key][0], parseInt(e.target.value) || 0] }))}
                      />
                    </div>
                  </div>
                )}
              </div>
            ))}
          </section>

          <section className="section bg-white/55 p-[6px_8px] border border-[rgba(25,24,20,0.18)] rounded-[10px]">
            <div className="flex items-center justify-between mb-1">
              <h2 className="section-title text-[9px] uppercase tracking-[0.16em] text-[rgba(25,24,20,0.5)]">Left Arm</h2>
              <button 
                onClick={() => toggleConstraints('armL')}
                className={`p-0.5 rounded transition-colors ${showConstraints['armL'] ? 'bg-black/10 text-black' : 'text-black/30 hover:text-black/60'}`}
                title="Toggle Constraints"
              >
                <Settings2 size={10} />
              </button>
            </div>
            {['ribL', 'bicepL', 'forearmL', 'handL'].map(key => (
              <div key={key} className="mb-1.5 last:mb-0">
                <div className="grid grid-cols-[52px_1fr_34px] items-center gap-1">
                  <span className="text-[9px] uppercase tracking-wider">{key}</span>
                  <input type="range" min={jointConstraints[key][0]} max={jointConstraints[key][1]} value={jointsRef.current[key].target} onChange={(e) => handleJointChange(key, parseInt(e.target.value))} />
                  <span className="text-[9px] text-right">{Math.round(jointsRef.current[key].angle)}</span>
                </div>
                {showConstraints['armL'] && (
                  <div className="flex items-center gap-2 ml-[52px] mt-0.5 opacity-60">
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">min</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][0]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [parseInt(e.target.value) || 0, prev[key][1]] }))}
                      />
                    </div>
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">max</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][1]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [prev[key][0], parseInt(e.target.value) || 0] }))}
                      />
                    </div>
                  </div>
                )}
              </div>
            ))}
          </section>

          <section className="section bg-white/55 p-[6px_8px] border border-[rgba(25,24,20,0.18)] rounded-[10px]">
            <div className="flex items-center justify-between mb-1">
              <h2 className="section-title text-[9px] uppercase tracking-[0.16em] text-[rgba(25,24,20,0.5)]">Right Arm</h2>
              <button 
                onClick={() => toggleConstraints('armR')}
                className={`p-0.5 rounded transition-colors ${showConstraints['armR'] ? 'bg-black/10 text-black' : 'text-black/30 hover:text-black/60'}`}
                title="Toggle Constraints"
              >
                <Settings2 size={10} />
              </button>
            </div>
            {['ribR', 'bicepR', 'forearmR', 'handR'].map(key => (
              <div key={key} className="mb-1.5 last:mb-0">
                <div className="grid grid-cols-[52px_1fr_34px] items-center gap-1">
                  <span className="text-[9px] uppercase tracking-wider">{key}</span>
                  <input type="range" min={jointConstraints[key][0]} max={jointConstraints[key][1]} value={jointsRef.current[key].target} onChange={(e) => handleJointChange(key, parseInt(e.target.value))} />
                  <span className="text-[9px] text-right">{Math.round(jointsRef.current[key].angle)}</span>
                </div>
                {showConstraints['armR'] && (
                  <div className="flex items-center gap-2 ml-[52px] mt-0.5 opacity-60">
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">min</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][0]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [parseInt(e.target.value) || 0, prev[key][1]] }))}
                      />
                    </div>
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">max</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][1]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [prev[key][0], parseInt(e.target.value) || 0] }))}
                      />
                    </div>
                  </div>
                )}
              </div>
            ))}
          </section>

          <section className="section bg-white/55 p-[6px_8px] border border-[rgba(25,24,20,0.18)] rounded-[10px]">
            <div className="flex items-center justify-between mb-1">
              <h2 className="section-title text-[9px] uppercase tracking-[0.16em] text-[rgba(25,24,20,0.5)]">Left Leg</h2>
              <button 
                onClick={() => toggleConstraints('legL')}
                className={`p-0.5 rounded transition-colors ${showConstraints['legL'] ? 'bg-black/10 text-black' : 'text-black/30 hover:text-black/60'}`}
                title="Toggle Constraints"
              >
                <Settings2 size={10} />
              </button>
            </div>
            {['hipL', 'thighL', 'shinL', 'footL'].map(key => (
              <div key={key} className="mb-1.5 last:mb-0">
                <div className="grid grid-cols-[52px_1fr_34px] items-center gap-1">
                  <span className="text-[9px] uppercase tracking-wider">{key}</span>
                  <input type="range" min={jointConstraints[key][0]} max={jointConstraints[key][1]} value={jointsRef.current[key].target} onChange={(e) => handleJointChange(key, parseInt(e.target.value))} />
                  <span className="text-[9px] text-right">{Math.round(jointsRef.current[key].angle)}</span>
                </div>
                {showConstraints['legL'] && (
                  <div className="flex items-center gap-2 ml-[52px] mt-0.5 opacity-60">
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">min</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][0]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [parseInt(e.target.value) || 0, prev[key][1]] }))}
                      />
                    </div>
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">max</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][1]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [prev[key][0], parseInt(e.target.value) || 0] }))}
                      />
                    </div>
                  </div>
                )}
              </div>
            ))}
          </section>

          <section className="section bg-white/55 p-[6px_8px] border border-[rgba(25,24,20,0.18)] rounded-[10px]">
            <div className="flex items-center justify-between mb-1">
              <h2 className="section-title text-[9px] uppercase tracking-[0.16em] text-[rgba(25,24,20,0.5)]">Right Leg</h2>
              <button 
                onClick={() => toggleConstraints('legR')}
                className={`p-0.5 rounded transition-colors ${showConstraints['legR'] ? 'bg-black/10 text-black' : 'text-black/30 hover:text-black/60'}`}
                title="Toggle Constraints"
              >
                <Settings2 size={10} />
              </button>
            </div>
            {['hipR', 'thighR', 'shinR', 'footR'].map(key => (
              <div key={key} className="mb-1.5 last:mb-0">
                <div className="grid grid-cols-[52px_1fr_34px] items-center gap-1">
                  <span className="text-[9px] uppercase tracking-wider">{key}</span>
                  <input type="range" min={jointConstraints[key][0]} max={jointConstraints[key][1]} value={jointsRef.current[key].target} onChange={(e) => handleJointChange(key, parseInt(e.target.value))} />
                  <span className="text-[9px] text-right">{Math.round(jointsRef.current[key].angle)}</span>
                </div>
                {showConstraints['legR'] && (
                  <div className="flex items-center gap-2 ml-[52px] mt-0.5 opacity-60">
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">min</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][0]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [parseInt(e.target.value) || 0, prev[key][1]] }))}
                      />
                    </div>
                    <div className="flex items-center gap-1">
                      <span className="text-[7px] uppercase">max</span>
                      <input 
                        type="number" 
                        className="w-8 bg-transparent border-b border-black/10 text-[8px] focus:outline-none"
                        value={jointConstraints[key][1]} 
                        onChange={(e) => setJointConstraints(prev => ({ ...prev, [key]: [prev[key][0], parseInt(e.target.value) || 0] }))}
                      />
                    </div>
                  </div>
                )}
              </div>
            ))}
          </section>

          <section className="section bg-white/55 p-[6px_8px] border border-[rgba(25,24,20,0.18)] rounded-[10px] col-span-2">
            <button onClick={resetPose} className="w-full py-1.5 bg-[#191814] text-[#f6f1e5] text-[9px] uppercase tracking-wider rounded-lg hover:opacity-90 transition-opacity">Reset Pose</button>
            <div className="mt-3 p-2 bg-white/40 rounded border border-black/5 text-[9px] leading-relaxed text-[rgba(25,24,20,0.6)]">
              <p className="font-bold mb-1 uppercase tracking-wider">Note on Background Triangles:</p>
              The blurred background triangles represent the "Kinetic Potential Field." They provide spatial depth and visual reference for the rig's movement within the virtual environment, acting as a non-interactive backdrop that highlights the figure's physical presence.
            </div>
          </section>
        </div>
      </aside>
    </div>
  );
}
