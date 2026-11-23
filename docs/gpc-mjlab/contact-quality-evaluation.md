# Contact-aware tracking quality: prototype (2026-11-17)

The Stage 1 success check (SuperMimic: pelvis height within 0.25 m and pelvis
tilt within 0.8 of the reference) passes rollouts that look wrong, such as a
jump done flat-footed or a crawl that drags the feet where the reference holds
them up. This prototype scores a rollout by body tracking and by whether key
bodies meet the floor the way the reference's do. It is a measurement only;
nothing was trained, and it is not an agreed spec decision.

## Measure (version 2)

Code: `src/push_mimic/tasks/tracking/rl/contact_quality.py`. Constants are
prototype choices, not calibrated.

- **Track**: per frame, the mean distance of the 15 tracked bodies after the
  training reward's torso-anchor alignment (`R.align_reference`), and the
  absolute pelvis height error. `track = mean_t exp(-body / 0.2 m)
  exp(-height / 0.2 m)`.
- **Limb contact**: nine groups (each foot, knee, hand, elbow/upper arm, pelvis
  with hips, torso with head) touch the floor when their lowest collision-geom
  point is within 3 cm. Every contact or air phase of at least 3 frames, in the
  reference and in the robot, is an event scored by the best fraction of its
  frames the other side agrees with, shifted by up to 0.1 s. A frame agrees
  when both sides are in the same state or their clearances differ by less
  than 10 cm.
- **Flight**: every ballistic whole-body flight (no group touching) in the
  reference or the robot is an event; the other side agrees in frames where
  every group is above 1.5 cm. A flight is ballistic when the pelvis loses
  vertical velocity at a rate of at least 0.5 g across it, and visible when its
  lowest body point peaks at least 8 cm up or it lasts at least 0.15 s. Ground
  phases are not flight events.
- **Contact** is the product over groups of the mean event score per group.
  **Quality** = track × contact. A rollout passes at quality ≥ 0.5.

### What changed from version 1, and why

Version 1 scored crawls that look correct at 0.01–0.30. Two causes:

- Tracking used the pelvis heading frame. On all fours the pelvis points at the
  floor and its yaw is noise: `crawl_ff_start_270_R_003` had a 26 cm
  heading-frame body error against 3.6 cm after torso alignment. Torso
  alignment is the reward's own rule.
- Limb contact required the robot to lift any limb the reference held 1.5 cm
  above the floor. Reference crawl feet and knees often hover 4–10 cm up where
  the robot plants them, which is not visible. The 10 cm tolerance still fails
  a hand at shoulder height or a belly on the floor where the reference is on
  all fours.

Loosening limbs would also let a flat-footed jump pass, so flight became a
separate, strict requirement. A height cutoff could not tell a short real hop
from a slow float above the floor: a 5.4 cm, 4-frame reference hop in
`jump_ff_180_R_001__A063` is visibly a jump, while crawl transitions hover 4–5 cm
for 10–30 frames. Free fall separates them. Over all reference flights, the
pelvis vertical deceleration is a median 0.78 g in advanced jumps and 0.67 g in
floor jumps (97–100% at least 0.5 g at every height). In crawls it is a median
0.29 g (16–27% at least 0.5 g), including 10 cm forward dives onto the hands.

### Controls

Kinematic trajectories scored against the reference; "rollout" is the
tracker's real rollout.

| Trajectory | Naive | Track | Contact | Quality |
| --- | --- | --- | --- | --- |
| `crawl_ff_start_270_R_003:0` rollout (looks right) | pass | 0.76 | 0.77 | 0.58 |
| `crawl_ff_loop_225_R_001:0` rollout (looks right) | pass | 0.80 | 0.98 | 0.78 |
| `crawl_003:0` rollout (bear crawl) | pass | 0.87 | 1.00 | 0.87 |
| `frog_jump_001__A359:0` rollout (lands every flight) | pass | 0.77 | 0.99 | 0.76 |
| Frog jump reference lowered to the floor (flat-footed) | pass | 0.95 | 0.00 | 0.00 |
| Crawl references with arms in the standing pose | pass | 0.52–0.71 | 0.06–0.52 | 0.03–0.32 |
| `crawl_003` / `crawl_ff_loop_225` with legs frozen at frame 0 | pass | 0.59 / 0.78 | 0.00 / 0.55 | 0.00 / 0.43 |
| `crawl_ff_start_270_R_003` with legs frozen at frame 0 | pass | 0.87 | 0.98 | 0.86 |
| Crawl references delayed 0.3 s | pass/fail | 0.59–0.80 | 0.79–0.99 | 0.48–0.68 |

The legs-frozen `crawl_ff_start_270_R_003` passes because its reference already
holds the legs off the floor, so the contacts match. A 0.3 s delay is a timing
error the 0.1 s contact shift does not catch; only tracking penalizes it.

### Version 3: visibility cutoff for flights (2026-11-17)

Version 2 failed `jump_ff_180_R_001__A063:0` (track 0.82), which the owner
judged fine, on one 4-frame (0.08 s), 5.4 cm hop the robot skipped: a single
missed flight zeroed contact. Flights now count only when visible (peak ≥ 8 cm
or ≥ 0.15 s, owner choice of the cutoff option over a size-weighted penalty).
Of the 1,338 ballistic reference flights in naive-pass advanced windows, 755
are visible (peak 0–5 cm: 1%, 5–8 cm: 22%, 8–12 cm: 97%, ≥ 12 cm: 100%).

| Set | Windows | Naive pass | New pass (v2 → v3) |
| --- | --- | --- | --- |
| Floor crawls | 2,091 | 1.000 | 0.947 → 0.949 |
| Floor jumps | 54 | 1.000 | 0.796 → 0.852 |
| Advanced jumps | 2,877 | 0.919 | 0.504 → 0.678 |
| Advanced windows with a visible reference flight | 688 | 1.000 | 0.000 |

`jump_ff_180_R_001__A063:0` now passes at 0.82. Frog jumps still pass 34 of
34, `jump_and_sit_R` still fails 6 of 6, and the flat-footed frog jump control
still scores 0. Borderline renders (all robot flat-footed): below the cutoff
and now passing, `jump_ff_180_R_003__A069` (6.6 cm, 0.10 s),
`jump_forward_002__A025_M` (6.8 cm, 0.10 s), `jump_ff_180_R_001__A470_M`
(7.7 cm, 0.10 s); above it and failing, `jump_ff_180_R_003__A376` (9.4 cm,
0.12 s), `jump_ff_270_003__A104` (8.7 cm, 0.16 s), `jump_right_001__A025`
(6.4 cm, 0.16 s). The hops on each side of the line look alike (short skip
steps); the cutoff awaits the owner's review of these renders. The tables below
are version 2 numbers.

## Setup

| Item | Value |
| --- | --- |
| Tracker | Latest Stage 1: `models/stage1/shoeft-b-shoes75_policy_0203061.pt` (iteration 203,061, sha256 `b4aa671a…`), trained on 15h basic, floor, getups and crawl, not on bones-advanced |
| Simulator | Native MuJoCo on CPU, `write_embodiment` training embodiment plus the training plane, nominal physics, bare feet, clean observations, training-code inference (the `gpc-evaluate-stage1 --shoes` bare protocol). Rollouts continue past a naive failure |
| Windows | Every matching clip from frame 0 in consecutive windows of up to 10 s (shorter than 1 s dropped), started from the reference state |
| Motions | Floor `164c84a2`, crawl `f13d344d`, getups `0079f8ca` (one prepared union) and advanced `230a5580` (prepared alone) |
| Clip patterns | Jumps `jump\|hop\|skipping\|leap` (hip-hop dance clips matched by `hop` excluded from jump numbers); crawls `crawl\|quadruped` |
| Code | `5e6a769` plus this prototype. `00856e9` later shrank the tracker sensor frame to 87 scalars, so this 90-scalar checkpoint no longer loads on main; rerun the evaluator on an 87-scalar tracker |
| Hardware | Vast instances 60983311 (version 1), 61000809 (version 2) and 61004824 (version 3): 52-core Xeon Platinum 8272CL, GPU unused, about 0.5 h each at $0.30/h; all destroyed |

```bash
push-mimic-evaluate-contact-quality --motions /root/data/motions-fcg --out /root/cq/crawl-fcg \
  --checkpoint models/stage1/shoeft-b-shoes75_policy_0203061.pt --clips 'crawl|quadruped' --workers 40
push-mimic-evaluate-contact-quality --motions /root/data/motions-fcg --out /root/cq/jump-fcg ... --clips 'jump|hop|skipping|leap'
push-mimic-evaluate-contact-quality --motions /root/data/motions-adv --out /root/cq/jump-adv ... --clips 'jump|hop|skipping|leap'
MUJOCO_GL=egl push-mimic-evaluate-contact-quality ... --out /root/cq/jump-adv --render 'jump_around_001__A494:0'
```

Version 2 scores were recomputed from the saved rollout states of the same
sweeps.

## Results (version 2)

| Set | Windows | Naive pass | New pass | Quality median |
| --- | --- | --- | --- | --- |
| Floor crawls | 2,091 | 1.000 | 0.947 | 0.77 (version 1: 0.07) |
| g1-crawl bear crawls | 48 | 1.000 | 1.000 | 0.88 |
| Getups, quadruped | 10 | 1.000 | 1.000 | 0.81 |
| Floor jumps (trained) | 54 | 1.000 | 0.796 | 0.74 |
| Advanced jumps (not trained) | 2,877 | 0.919 | 0.504 | 0.79 |

- **Jumps fail exactly when the reference jumps.** Of the advanced windows that
  pass the naive check, the 1,197 with a ballistic reference flight pass 0.2%
  of the time. The robot misses 1,335 of 1,338 flights and is airborne for 30
  of 12,706 reference flight frames. The other 1,447 windows have no reference
  flight and all pass; a rendered example (`jump_ff_180_R_001__A047`) steps
  through its turn without leaving the floor.
- **Floor jumps by family.** Frog jumps pass 34 of 34 windows (1 of 118
  flights missed). `jump_and_sit_R` fails 6 of 6 (flat-footed). The
  jog–turn-jump–crawl clip fails in the windows that contain its jump.
- **Crawls pass unless contacts differ visibly.** The remaining 5% of floor
  crawl failures are mostly foot groups. Rendered examples drag their feet on
  the floor where the reference keeps the lower legs raised.

| Window | Naive | New | Quality | Note |
| --- | --- | --- | --- | --- |
| `crawl_ff_start_270_R_003__A214:0` | pass | pass | 0.58 | version 1: 0.01 |
| `crawl_ff_loop_225_R_001__A215:0` | pass | pass | 0.78 | version 1: 0.30 |
| `crawl_003:0` | pass | pass | 0.87 | bear crawl |
| `crawl_ff_start_180_R_001__A214:500` | pass | fail | 0.30 | feet dragged, reference legs raised |
| `crawl_ff_start_270_R_001__A215_M:0` | pass | fail | 0.29 | feet planted where the reference lifts them |
| `jump_around_001__A494:0` | pass | fail | 0.00 | 15 of 15 flights missed |
| `broad_jump_003__A362:0` | pass | fail | 0.09 | airborne 1 of 22 frames |
| `jump_ff_180_R_001__A063:0` | pass | fail | 0.00 | 5.4 cm hop done flat-footed |
| `jump_and_sit_R_002__A533:0` | pass | fail | 0.00 | flat-footed jump, then sits correctly |
| `frog_jump_001__A359:0` | pass | pass | 0.76 | lands every flight |

## Limitations

- Constants (3 cm contact height, 10 cm limb tolerance, 0.5 g free fall,
  0.1 s shift, 0.2 m sigmas, 0.5 pass line) are uncalibrated. They were tuned
  against these renders and controls, not against human labels.
- Limb tolerance hides contact differences of under 10 cm, and legs frozen in
  the air pass when the reference also holds them up. Timing errors above
  0.1 s fall to the tracking term alone.
- Some references do not sit on the floor: `idle_crawl_loop_002__A215` touches
  only with one knee while the rest hovers, and the robot fails it (0.25)
  although it cannot follow it.
- Native MuJoCo, nominal physics, clean observations, one window seed, no
  shoes. The advanced set is outside the tracker's training corpus.
- Visual verdicts came from rendered videos reviewed by a model and by frame
  inspection; one model verdict (a robot "falling on its back") was wrong.
- Per-window results, logs and videos are kept outside Git in the orb under
  `runs/cq-vast/` (version 1), `runs/cq-v2/` (version 2), `runs/cq-v3/`
  (version 3, with rollout states and per-flight sizes) and
  `.amp/in/artifacts/contact-quality*/`.
