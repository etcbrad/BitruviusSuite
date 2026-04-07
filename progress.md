Original prompt: PLEASE IMPLEMENT THIS PLAN:
# IK Refinement Plan

## Summary
Refactor the core IK so each body control has one clear meaning and the system reacts differently when a foot is planted versus floating. Keep a single intent selector with a small set of labeled modes, and use it to tune how strict, biomechanical, or expressive the motion feels.

## Key Changes
- Core control semantics
  - `navel` becomes hip swivel and trunk orientation, not a generic whole-body drag.
  - `pelvis` becomes vertical sit/stand and compression/extension.
  - `V` / `spine` becomes upper-body lean with leg compensation.
  - `head` becomes static-first reach: keep the torso calm when possible, move it only as needed.
- Foot state and ground response
  - Add per-foot state for `planted`, `floating`, and `transitioning`.
  - When one foot is planted, the other foot gets swing/compensation behavior.
  - When both feet are floating, use a softer, more symmetric solve.
  - Replace the current ground lift with a weighted ground ripple that propagates through root and pelvis based on load transfer.
- Intent presets
  - Keep one control: `IK Intent`.
  - Use three labeled modes only:
    - `Predictable` for cursor-first, least-surprise behavior.
    - `Biomechanical` for planted balance and conservative compensation.
    - `Expressive` for looser upper-body lead and stronger ripple.
- Interaction cleanup
  - Keep drag handles cursor-led with no click teleport.
  - Make core handles and limb handles follow the same pointer-down contract.
  - Keep the existing on-screen control legend visible so interaction rules are always discoverable.

## Test Plan
- Drag `navel`: pelvis swivels, feet stay anchored if planted.
- Drag `pelvis`: body rises/sinks and compresses without sideways skips.
- Drag `V / spine`: upper body leans, legs compensate, planted foot remains stable.
- Drag `head`: head moves with minimal torso motion first.
- Drag one foot while the other is planted: planted foot remains fixed and the free side swings.
- Confirm limb IK still works and the build remains green.

## Assumptions
- No extra user-facing toggles beyond the existing `IK Intent` and current physics controls.
- “Pinned” means a world-space anchor; “floating” means the solver can move the foot to satisfy balance.
- The ground ripple should stay subtle in `Predictable` and stronger in `Expressive`.

## Notes
- Added foot support state tracking with hysteresis-like transitions.
- Replaced the guessed centerline snap offsets with actual control-point lookups so the core handles stop drifting to approximate positions.
- Ground mode now includes stronger ripple and a single-support balance bias.
- Exposed `window.render_game_to_text` so the rig can be inspected directly during browser probes.
- Switched drag handling to ref-backed pointer tracking so the first move after pointer-down is not dropped.
- Remapped the visible root handle to `navel`, which was the missing link for the intended hip-swivel control path.
- Added direct pointer-down handlers to the visible body surfaces so limb dragging works off the limb itself again, not just the tiny joint circles.
- Verified via browser probe that clicking and dragging a thigh path now starts `g-thigh-l` drag state.
- Removed the delayed binding-frame flip that was causing the pose to drift into a different render frame after load.
- Removed the automatic startup IK resync so the authored starting pose stays put instead of being reinterpreted as live support data.
- Removed the dead `isBinding` / `isBindingRef` split and the unused `CenterlineKey` alias.
- Removed unconditional core IK re-solves so inactive centerline targets stop feeding the solver back into itself.
- Normalized DOM id lookup for `getPos`, which now matches the actual SVG ids for feet, limbs, and core joints.
- Split surface drags from joint drags so clicking a body surface now maps to the nearest intent target instead of only turning the raw joint knob.
- Verified in a browser probe that dragging the left thigh surface now resolves to `footL` IK and moves the leg through the solver.
- Fixed the actual IK animation path: the main tick had been skipping every IK-chain bone, so targets moved but the visible skeleton stayed frozen.
- IK-driven bones now interpolate toward their targets again, with a slightly faster follow rate so the body reads the solve instead of lagging behind it.
- Tightened the foot support threshold so a dragged foot can plant against its own contact history instead of waiting for an over-wide ground cutoff.
- Added a small load-based settle when one or more feet are planted so the torso can compress and the knees can read a grounded bend.

## TODO
- Tune single-support swing height and ripple strength if the gait looks too stiff or too bouncy.
- Confirm no regressions in limb drag hit-testing.
- If more performance cleanup is desired, collapse the remaining explicit IK resync timers into a single intentional capture path instead of implicit follow-up syncs.
- If the ground feel still reads too rigid, tune the support sink and foot plant hysteresis together rather than independently.
- Mouse-based drag fallback was added at the SVG level because the probe environment was delivering `mousemove`/`mouseup` without a reliable `pointerdown`, which prevented IK drags from starting even when the click landed inside the visible surface fill.
- Verified with a browser probe that a confirmed inside-fill thigh point now advances `g-thigh-l`, `g-shin-l`, and `g-pelvis-stack` across multiple drag moves instead of freezing after the first step.
- Captured a screenshot after the fallback drag and confirmed the rendered rig visibly changes pose while the IK controls remain live.
- Added strict navel limits: capped root pull per update and clamped swivel-driven rotation steps so the navel control stays in place instead of spiraling.
