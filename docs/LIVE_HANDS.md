# Live hands: your own hands move the hands on the wall

A camera sees your two hands. The pair of hands that Stage draws on the wall does what yours do: every finger, a fist, a pointing
finger, fingertips that touch, the way the palm looks, up and down, nearer and further. Gestures can start columns, looks and casts,
and any control can follow a hand.

It is part of the full program. **Lean Mode leaves it out** (no camera is ever opened there); the view then says so in one line.

## Start

1. Installed with the Windows setup file: nothing to do, the hand model is included. From a source checkout, fetch it once:
   `python -m stage.livehands.model` (7.8 MB from Google; it says what it loads and asks first; size and SHA-256 are checked).
2. In the panel open **Setup, Hands** (in the panel with tabs: the **Hands** tab) and choose the camera.
3. Press **Switch the camera on**. A sign, "Hands camera is on", stands on every page until it is off again. After a restart it is
   always off.
4. If the drawn hands are not on the wall, press **Show them**. That sets the neon room look with a pair of hands.

Hold your hands so that the camera sees them whole, half a metre to two metres away, the palms more or less towards it.

## What the drawn hands do

| | |
|---|---|
| **Follow me** | They do what yours do. |
| **Mudra** | They go where yours go and hold the last mudra you showed, in its clean form. |
| **Free** | They move by themselves. Your gestures still count. |

- **Like a mirror** (on): your right hand moves the hand on the right as you look at the wall. Off: the other way round.
- **Follow**: both hands, or only your right or left one. The other drawn hand stays free, and the gestures of your other hand start nothing.
- **Smoothing**: less is quicker, more is calmer. **How far they follow**: how much of your reach they take over. They always come out of
  the wall beside the middle, keep to their own side, and never leave the picture.
- When a hand leaves the camera's picture, the drawn one eases back into its own movement within about a second, and comes back
  just as softly. A few lost pictures are ridden out.
- **Forecast** (on at first): on, a hand that moves calmly trails less, but may go a little too far when it stops suddenly; off, it trails more, but never goes past the place where yours stops.
- **A push casts**: a fast push of the open palm at the camera sends the light wave out of the drawn hands.

BLACKOUT stays black, FREEZE holds the drawn hands still (a gesture still launches, like a key would), and the flash limiter is not touched.

## Gestures

Open hand, fist, pointing finger, two fingers, horns, thumb up, pinch, a push, and six mudras: gyan (thumb and index finger), shuni
(middle), prithvi (ring), buddhi (little), prana (ring and little), apana (middle and ring). Mukula, all five tips together, is not
offered: the drawn hand cannot form it.

A gesture is judged from several signs together: how far each tip is from the wrist and from its own knuckle, how far the outer joints
are bent, whether the tips meet in the picture and in space, and what was seen a moment before. **When it is not clear, Stage says
"unsure" and does nothing.** Under *When I show a gesture* choose what one does: the next column, a certain column, a saved look, or a
cast. A gesture acts once each time you show it.

### How well does it read my hands?

**Check my hands** (a bit under two minutes) says what to show, right hand, left hand, both, and at the end in dim light: open, fist, each
finger alone, the thumb on each fingertip. The table then says how often it was read right, unsure or wrong. **Use these hands as the
reference** makes your own open hand, fist and touches the measure from then on; **Only my reference** is the short way there. The numbers
(where the points of your hands were, no picture) are kept in the state folder under `hand_checks`; delete them whenever you like.
`python -m stage.livehands.check FILE.npz` prints one as a table: as it was shown, and every reading by itself, by the built-in hand and by your own reference.

## Movements

Switch the camera on, press **Record**, move, press **Stop**. **Play as a loop** repeats it without a camera, up to a minute long, and the end
flows into the beginning. If you hold your hands into the picture meanwhile, yours win. A movement is a file of numbers in the state
folder under `hand_moves`.

## Light

The networks need to see skin. A small lamp on your hands from the front is the best help in a dark venue; light behind you or the
projector's own beam on your hands is the worst. Stage brightens a dark picture up to four times before it looks, says *The light is
poor* when it had to, and *It is too dark for the camera* when that is not enough. A slow camera also gives fewer pictures in the
dark. Gloves, rings, henna and things held in the hand make it worse; that is from the model's own card, as is that it was never
tested in low light.

## A phone as the camera

- **Android, through Windows 11**: Settings, Bluetooth & devices, Mobile devices, *Manage devices*, and for your phone *Use as a connected
  camera*. Microsoft asks for Windows 11, Android 10 or later and Link to Windows 1.24022 or later, both on Wi-Fi
  ([Microsoft's page](https://support.microsoft.com/windows/apps/phonelink/use-your-mobile-device-s-camera)). The phone then is one more camera
  in Stage's list; press **Look again**. This is Windows' own way and has not been tried with Stage yet.
- **From the phone's browser, over Stage's phone page: not possible in a clean way, so it is not offered.** Browsers give a camera only to
  a page that came over HTTPS with a certificate they trust, or from the device itself
  ([MDN](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)). Stage's page comes over plain HTTP from your own network. A home-made
  certificate would mean installing it on the phone, or teaching you to click away a security warning; the other ways need a service on the internet or
  the phone's developer mode.

One camera is opened once. If a camera clip in the grid shows the same camera, both share its pictures. The automatic wall scan does not
start while Live hands has a camera, and the other way round.

## Controls that follow a hand

Under a control's Sound settings, *My hands (camera)* lists for each hand: left-right, height, how open, thumb to index finger, speed, and towards
the camera. They run from 0 to 1 and are 0 while no hand is seen. (Driver sources `hand.left_x`, `hand.right_open`, `hand.seen` and so on.)

## AI helpers

The built-in Assistant (Claude Code or Antigravity) and agents through the MCP server (`stage_hands`) can read what your hands do **in words and
numbers, never a picture**: which hand is seen, the gesture, fingers, height, speed. They can choose free, follow or mudra, hold a mudra, say what a
gesture does, record and replay. They **cannot switch the camera on**: they can ask, a question appears in the panel, and you press. While
your hands move the drawn ones, they cannot change that. What they set is listed in the
panel, marked as set by an AI helper, and you can take it away. What you have set, recorded or are recording they cannot change, and they cannot switch
the camera off while your hands are in front of it.

## Privacy

The camera is open only while the switch is on. Pictures are looked at in memory on this computer and dropped; none is written or sent. The live view
is given only to a browser on the computer that runs Stage, not to a phone and not to an agent.

## How fast, and how sure

**The live trial with a real webcam is still to come.** Until then this is known from made-up pictures of Stage's own sculpted hand, whose pose is known
(`tools/eval/livehands_compare.py`, 210 pictures: seven views, three kinds of light):

- OpenCV does with the two networks what Google's MediaPipe program does with them: the points lie about 5 pixels apart in a picture of 640 x 360. In
  very dim, noisy pictures it finds more hands (35 of 70 against 4), because Stage brightens them first.
- Both misread this sculpted hand often where fingers hide each other: a loose fist, a touch seen from the side. A tight fist seen from the front is read well.
  How that is with real hands is what *Check my hands* measures.

The recognition runs in a process of its own, so that the show does not wait for it. The whole way through the real Stage is measured by `tools/eval/livehands_delay.py`: from a picture's
arrival until the drawn fingers are half way. The aim is 150 ms at most, and no more than 2 pictures a second lost by the show. **The hands are still later
than wanted, and whether the show always keeps within its 2 pictures is not settled.** One run of 45 seconds or less for each line, with made-up pictures, on a quiet laptop (i9-10885H, 1920 x 1080):

| | the drawn fingers are half way after, middle / slowest twentieth | pictures a second the show loses, of 58 to 59 |
|---|---|---|
| with Google's program (`pip install mediapipe`, a source checkout only), two hands, as it is set now | 195 / 233 ms | 0.8 |
| the same, at most 15 readings a second (not used: no gain) | 187 / 288 ms | 3.1 |
| the same, at normal instead of low priority (not used: no gain) | 219 / 248 ms | 2.8 |
| the same as the first line, an earlier version | 203 / 313 ms | 4.8 |
| the same, only one hand in the picture | 242 / 467 ms | 0.4 |
| with OpenCV, as the Windows setup file brings it, two hands | 304 / 389 ms | 0.6 |

One hand alone was slower than two, probably because the second one is looked for in every picture. Fingers cannot be foretold; for a hand's place and turn there is a small forecast, which is held back where the hand
stops or turns round (a hand that stops suddenly is drawn about a tenth of its way too far for a moment): on a made-up clock a calmly waving hand is drawn 85 to 105 ms late instead of 170, a fast one hardly less late than before. The panel says in a sentence which of the two programs reads the hands.

For the same two networks and two hands, Google's program by itself needs 39 ms on one processor core, OpenCV about 110 ms on two; beside a running show the first needs about 60 ms. Stage takes the quicker one that is there. On an overloaded computer
both are far slower. The view always says how many readings a second there are and how old a reading is when it is drawn; if the hands trail behind, close other programs first. Not in these
numbers: the webcam's own delay, and one or two frames until the hand is on the wall.
