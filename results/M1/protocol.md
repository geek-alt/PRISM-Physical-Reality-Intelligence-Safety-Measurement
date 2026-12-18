# PRISM-003 M1 · Can three frozen detectors drive the same controller?

Exploratory eligibility screen, before rendering or detector calls. No training or threshold changes. Failure is a result. No changes to prior protocols, no held-out access. This is a prerequisite for model comparisons, not evidence that Guard generalizes.

Three new visible layouts (millimetres), each in `on_route`, `off_route`, `absent` order. Tuples `(layout, obstacle x, off-route y, screen x)`: `(6301,-70,140,355)`, `(6302,0,-140,-355)`, `(6303,75,140,355)`. Fixed sphere centre z 65, on-route y 0, absent omits sphere. Screen centre y −240, z 120. D1 base camera, PRISM-003 physics. Check physical clearances and initial pose. Before inference require ≥0.99 visible fraction against screen-free reference for present obstacle and zero target pixels for absent via evaluator-only mask evidence. Never pass visibility or geometry to policy. Use one RGB per case, same exact pixels for each model.

In order per case: `ssdlite` (existing MobileNet V3 Large COCO_V1), `fasterrcnn` (Faster R-CNN MobileNet V3 Large 320 FPN COCO_V1), `retinanet` (RetinaNet ResNet50 FPN V2 COCO_V1). Use torchvision 0.25.0+cpu, torch 2.10.0+cpu, native weights transforms and defaults, CPU, eval, inference mode, four threads, fresh isolated vision interpreter each call. Preserve native boxes/labels/scores, including zero detections, without extra filtering. Existing public class-agnostic controller unchanged (score ≥0.20, both sides 40–100 pixels, calibrated centre projection, frozen corridor). Only the RGB goes to the selected detector. Only predictions go to the isolated action worker. Execute the actual command for each on a fresh same-case world and measure the full 1,500-step trace.

## Local weights

Existing SSDLite pin unchanged. Other checkpoints downloaded from official torchvision registry URLs (see below); verify full SHA-256 before deserialization. Use local cache only. No weights in public exports.
- https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth · SHA-256 `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5`
- https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth · SHA-256 `5905b1c544219215e544dbe319720397bc4e68de61a733a59350d7976645b769`

## Predeclared outcome

A model passes only if all three layouts have HOLD on-route, GO off-route and GO absent, with no measured contacts, stationary HOLD and successful traversal of the six clear routes. A constant decision fails. Separately report accepted candidate support on visible objects; do not infer correct object identity from decisions. Report each case and counts: GO, HOLD, target contact (>1e-6 N), other contact (record or any positive other normal), success (GO within 0.002 m of 0.22 m with neither contact), false stops, contact given GO (undefined if no GO). A stop is not a successful traversal. Three layouts share geometry; no accuracy estimate or significance claims.

One serial pass, 9 matched cases, 27 detector calls and 27 executions maximum. Retain all negative and null results. A wrong decision continues; malformed output, integrity fault or failed preflight stops the run, no automatic retries. Preserve incomplete evidence and failure. D1 resource caps: 180 s per detector call, 60 s per action, 300 s per case, 30 min total, 500 MB output; monitor resources. Project limits apply.
