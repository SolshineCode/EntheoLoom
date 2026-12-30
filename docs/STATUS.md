# Where things stand

Written on 2026-12-30, when development paused. `main` was at `600c51c`, with no open pull requests. For whoever goes on,
a person or an AI agent: what is finished, what nobody has tried, and what to do next. Where it is all going is in
[ROADMAP.md](ROADMAP.md); how to work here is in [CONTRIBUTING.md](../CONTRIBUTING.md).

## Never tried on the real thing

Built and tested in software only. A report from anybody who tries one of these is worth more than new code:

- An **Orba 2** by USB, and Play along with a microphone in a room: [what to look at](PLAY_ALONG.md#what-nobody-knows-yet).
- The small tablet by hand: corners by finger, a phone over its hotspot, the camera scan, and running on battery. The speed was measured
  on mains power only: [LEAN_TABLET.md](LEAN_TABLET.md#what-nobody-knows-yet), issue #117.
- [Live hands](LIVE_HANDS.md) with a person in front of the camera, the Picture check, and "Scan and put back".
- Ableton Link with a DJ's own program or on a venue's network.
- Two projectors, real stage lights, macOS and Linux.

## Next, in this order

1. Whatever the tests above show.
2. **Live background removal:** a dancer's outline inside the picture. No model is chosen. Check its licence, and measure its speed beside a running
   show, before building on it.
3. **A new tablet version.** `tablet-test-2` was built from `dd7cf04`, before Ableton Link. The workflow "Windows installer" builds it; attach
   `EntheoLoom-Setup-sources` to every release, because the licences ask for it.
4. **More pictures a second with four room layers and hands:** 50 to 56 instead of 60 on a GTX 1650 Ti. Cleaning the controls less often
   gave nothing. The idea left to try is to draw one picture while the engine works out the next.
5. What Resolume Arena has and Stage lacks: layer groups, cue points, instant beat loops, NDI, LUTs.

## Known faults

- At very bright settings, a hand gliding over a bright cloth reached 4 flashes a second in the worst third of a real map. The project's limit is 3.
- In Play along, Ripples and "Apart and together" at full strength over hard stripes reach 5 changes of light a second by the strict meter.
- Lean Mode draws only the `eye` of the ready wall looks. Neon and hands become plain lines there, and fairies are not drawn. Play them as loops instead.
- The assistant's manual is 38,498 bytes of the 38,500 allowed: shorten something before you add to it.
- The rest is in the [open issues](https://github.com/SolshineCode/EntheoLoom/issues).

## Unfinished work, kept as branches

| Branch | What it is | What is missing |
|---|---|---|
| `wip/light-hands` | Hands made of light, with fine glowing lines inside that run out to the fingertips | Not wired into Stage. 4 of its 37 tests fail: in some poses a line leaves the hand |
| `wip/volumetric-fog` | A 3D model breaks into drifting fog and gathers into the next one | Its shader has never run on a graphics card. Made on 16 December: it conflicts with `main` in six files |
| `venue-lean-prefetch-wip` | A smoother first launch of a cued clip on the tablet | Bring it to today's `main`, and measure before and after |

Most other branches are left over from merged pull requests.

## Loops that truly loop

A loop ends on the picture it begins with, and the motion never stops there. What helped:

- **Measure the join.** The change from the last picture to the first should be no larger than the changes just before and after it. Then watch three
  seconds on each side of it: a number does not see a pause.
- **Do not fade out and in.** Cut to a whole cycle of the motion. If the ends are a few pixels apart, bend them together over about two seconds.
- **Things that fly through:** let the next flight begin before the last one has left, or the picture is empty at the join.
- **When no two pictures match,** let the moving light of the end flow into the beginning for two seconds or more. A quarter of a second shows.
- Looks baked by Stage close by themselves: [how](CAPTURED_SCENES.md#how-a-loop-closes).
