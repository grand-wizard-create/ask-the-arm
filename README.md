# Ask the Arm

Type a yes/no question about the blocks on your desk, such as "are two blocks stacked?". The SO-101 looks
with its wrist camera from six fixed places, a vision model answers, and the arm nods for yes or shakes its
head for no. It never touches the blocks.

**Preview.** The tests on 2026-12-14 used a stand-in model server and the simulated SO-101 only. This app has not
yet run on a real robot or a real camera, and its poses come from the arm's model (its URDF), not from
measurements on a real arm. See "What was tested".

## What it does, honestly

1. You type a question.
2. The arm visits six fixed viewpoints and takes one picture from its wrist camera at each: high on its
   left, in the centre and on its right (the camera about 18 cm above the table, looking down at the
   blocks), then low and side-on from its right, the centre and its left (about 8 cm above the table,
   looking across them).
3. One call to a vision model (Claude Sonnet/Opus via OpenRouter: Sonnet first, Opus if Sonnet fails)
   gets the six pictures and your question. It answers with one sentence (how many blocks, where, which
   are stacked) and YES or NO.
4. The arm moves to a pose that faces you and nods (YES: the wrist bends 17 degrees up and down, three
   times) or shakes its head (NO: the base turns 20 degrees each way, three times). Then it goes back to
   where it rests. If the answer has no clear YES or NO, it goes back without a gesture.
5. Each question is saved in the app's data folder, under `runs/<date-time>/`: the six pictures,
   `question.txt` and `answer.json` (the answer, the sentence, the model, the cost and the time it took).

**The model only answers.** It never chooses a pose, a speed or a move: every pose is fixed in this
app, and the arm holds still while the model thinks. The gripper stays nearly closed the whole time and
never grips.

## What it runs on

- **The SO-101 follower arm with a wrist camera.** On the real arm the app needs the wrist camera and an
  OpenRouter key. Not yet run on a real arm.
- **The simulated SO-101 follower: rehearsal only.** The simulated arm has no camera, so the app runs the
  tour and both gestures (first the nod, then the shake) with no picture and no model call. Nothing is
  answered. The `rehearse` setting does the same on the real arm, which is a good first run.

## What was tested

All on a Mac, on 2026-12-14, with no camera, no microphone, no real robot and no real model:

- Every viewpoint, the present pose and every gesture pose pass the SDK's SO-101 planner, with its floor
  raised by 50 mm for the camera housing, and this app's block-area check. So do the ways between them,
  sampled every degree, the way out from the folded rest pose, and the way back to rest from every view.
- Whole questions on a recording stand-in arm with drawn pictures, against the SDK's stand-in OpenRouter
  server: one model call with six pictures, the nod for YES and the shake for NO, the saved files, the
  fallback to Opus, reading the answer (the JSON fields, and the `ANSWER: YES` line as a fallback), the
  budget refusing a call, Stop during the model call, a typed `stop`, a camera that is not on the wrist, and
  a camera that stops sending pictures partway through the tour.
- Every target the app sends stays inside the arm's limits, at most 34 degrees a second, one small step a
  tick.
- A rehearsal on the SDK's simulated SO-101 follower, under the SDK's own `run()`.
- `monorobot build` packages it.

## What you need

- An SO-101 follower arm with a camera on its wrist, looking along the gripper.
- 4 to 6 toy blocks, 2 to 4 cm each; stacks at most 8 cm tall.
- A plain mat or sheet for the blocks' area, in front of the arm: from 26 to 40 cm out from the centre of
  the arm's base (the axis it turns on), and 24 cm wide (12 cm each side of straight ahead). Keep the
  blocks inside it and everything else out of it.
- An OpenRouter key with a credit limit on it (a few dollars is plenty).
- Room around the arm: it turns 25 degrees each way, and rises to about 30 cm.

## Set it up

1. Install Ask the Arm in Robot App Store, and add your OpenRouter key to it in Settings, API keys.
2. In My robots, open your SO-101 follower, then Cameras, and pick the wrist camera. The app checks that
   the pictures change as the arm moves; if they don't (a camera on a stand, say), it asks no model and
   tells you to pick the wrist camera.
3. Fold the arm to its rest pose, put the blocks in their area, and click Run.
4. For a first run, turn on `rehearse` (see Settings): the arm shows its six viewpoints and both gestures
   with no model call. Watch that it clears the blocks and the desk.

From a terminal:

```
monorobot pull grand-wizard-create/ask-the-arm
monorobot robot bind hf_so101_follower --kwarg port=<port>
export OPENROUTER_API_KEY=<your key>
monorobot start ask-the-arm
```

Replace `<port>` with your arm's USB port. robot.yaml opens camera 0 for the wrist; if your wrist camera is
another one, pick it in My robots, or give its number in a run settings file (`devices: wrist: kwargs:
{device_index: 1}`) with `monorobot start ask-the-arm --binding <file>`.

## Ask it things

Type in the box in Robot App Store's Run view and press Enter. From a terminal, save your question in
`request.txt` in the app's data folder (`data/` beside the app when you run it from its folder); each save
is one question. A question is at most 300 characters. One that comes while the arm is busy waits for it
(only the newest waits).

Things to try: "are two blocks stacked?", "is there a red block?", "are there more than three blocks?",
"is the blue block left of the green one?".

Type `stop`, `wait` or `halt` to end the question now: a model call in flight is dropped and the arm goes
back to rest.

## Settings

`settings.json` in the app's data folder; every key is optional, and a wrong value keeps its default (the
run log says so).

| Setting | Default | What it does |
|---|---|---|
| `rehearse` | `false` | On the real arm, run the tour and both gestures with no camera and no model call |
| `area` | "the area marked out for the blocks on the desk in front of the arm" | How the model is told where the blocks are |
| `question_budget_usd` | `0.25` | The most one question may spend on the model, $0.01 to $1 |
| `run_budget_usd` | `2.00` | The most one run may spend; after it, the app takes no more questions, $0.25 to $10 |

## What it costs

Our estimate from OpenRouter's list prices, not measured: one question sends six pictures and about 250
words of text, and costs under a cent to about two cents with Sonnet. The most one question can cost is about
$0.09: Sonnet and then Opus both billed at their worst (the app counts Opus at $4 and $20 per million
tokens in and out). Each question stops at $0.25 and each run at $2.00, and the key's own credit limit
caps everything across runs.

## Safety

- Every pose is fixed and checked before anything moves: by the SDK's SO-101 planner (four points of the
  arm, the elbow, the wrist, the base of the gripper and its tip, stay at least 65 mm above the table:
  the planner's 15 mm plus 50 mm for the wrist camera's housing, which it does not check) and by this
  app's own check that none of those points enters the space over the blocks' area (the area plus 2 cm
  all round, up to 13 cm high). The ways between poses are checked every degree, and so are the way out
  from where the arm starts and the way back to rest from every view; if any is refused, the arm doesn't
  move and the run log says why. The way back to rest is checked again just before it is sent; if it is
  refused then, the arm stays where it is.
- These checks cover only those four points, not the arm's whole body or the camera, and they don't
  detect the blocks or anything else on the desk: they rely on the blocks being inside their area and on
  the arm's calibration. Keep hands and other things out of the arm's way.
- Every move streams one small step per tick at 34 degrees a second, the gestures included. A gesture
  takes about 6 seconds (the nod) or 7 (the shake).
- Stop in Robot App Store holds the arm where it is at the next tick, even while the model is thinking
  (the call is dropped). In a terminal, the first Ctrl+C ends the app and the arm folds back to rest by
  its own driver's path, which this app's block-area check does not cover; a second Ctrl+C stops it where
  it is. The run log says what happened.
- The six pictures go to OpenRouter and the model's provider. Don't put anything in view you don't want
  sent.

## Limits

- The answer is a model's guess from six fixed pictures. Stacked blocks, blocks hidden behind others and
  look-alike colours can be miscounted, and it can be confidently wrong. It never looks again or closer:
  the viewpoints are fixed, and the model can't move the arm or ask for more pictures.
- It knows nothing about the desk but what the pictures show and the `area` words.
- One arm and one camera mount were assumed: the poses come from the SO-101's URDF, and a wrist camera
  looking along the gripper. Another mount may need other poses.

## Not measured yet

- Whether the six poses show the whole area on a real arm and camera, and whether they clear real blocks.
- How often the answers are right, and how long a question takes (the tour is about 15 seconds; the
  model's time is not measured).
- The camera check (how much the pictures must change) on a real wrist camera and on a camera on a stand.
- The cost per question.

## Stop it

In Robot App Store, press Space or Esc. In a terminal, press Ctrl+C: the arm folds back to rest. Press
Ctrl+C a second time to stop the arm where it is.

## Credits: adapted from Hebbian RUA

Adapted from the Inspect Blocks example in Hebbian Robotics' RUA (https://github.com/Hebbian-Robotics/rua, commit bda5b94, files examples/applications/inspect-blocks/inspect_blocks.py and schemas/robot-context.json), MIT, Copyright (c) 2026 Hebbian Robotics. We adapted the prompt wording, the nod/shake gesture and its 0.3/0.35 rad amplitudes, and the safety lines. What differs: fixed viewpoints, no model-driven motion, a different model, and none of RUA's server, compiler or driver code. Not affiliated with or endorsed by Hebbian Robotics.

We did not reproduce the example's adaptive inspection, where the model moves the arm to look closer. The
MIT License text is in `licenses/hebbian-rua-MIT.txt` and, in the built package, in `NOTICE`.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
