# Projection mapping on a small tablet, by itself

A small tablet in [Lean Mode](LEAN_MODE.md) maps the wall and plays the show. No second computer is needed. It was built for a
Dell Venue 11 Pro 7130 with a projector on its Mini-HDMI port.

> [!IMPORTANT]
> **Nothing on this page has run on the tablet yet.** It was tested in simulation, in a browser with made-up touches at the
> tablet's screen sizes, and with a software renderer on a build machine that says nothing about speed. The speed test below
> is there to find out.

Getting it, testing it and improving it on the tablet: [LEAN_TABLET.md](LEAN_TABLET.md).

## Start

- **The tablet zip** (`EntheoLoom-Tablet-*.zip`, made by the "Windows installer" workflow): unpack it and open `START HERE.html`.
  Nothing is installed. Its loops, shows and settings stay in its own folder `my files`, so an EntheoLoom that is already there is
  not touched.
- **From the source or an installed copy:** `entheoloom tablet` (`--phone` to control it from a phone too).

Windows must *extend* the desktop to the projector (Windows key + P). The picture goes to the projector and a touch page opens on the
tablet. With one screen only, the page says what to do.

## Map by touch

**MAP THE WALL** on the phone page, **Map by touch** in the full panel's Setup, or `?map=1` in the address.

- **+ Four corners**, then drag each round corner while looking at the wall. A magnifier shows what is under the finger.
- **+ Draw an outline**: tap up to 8 corners. **+ Point** and **- Point** change it later.
- Drag inside a surface to move all of it. The arrows move the chosen corner, or the whole surface, by 1, 5 or 20 projector pixels.
  **Slow finger** moves a corner a fifth as far as the finger.
- **Column** and **Arch** curve it. **Film**, **Lines** and **Black** choose what it shows.
- **Undo** takes back one whole drag. The mapping saves itself and is the same one the Mapping view edits.

## Keeping up

Mapping draws every surface at the size of the output window. In Lean Mode the surfaces are instead drawn within **960 x 540** and
stretched over the window once. Outlines get a little softer, corners stay where they are. The page offers other sizes, up to the
projector's own.

When more than 15 % of the pictures of the last four seconds come late, one thing is turned down, in this order:

1. the looks that cost most
2. all looks (effects, and the room look)
3. the third layer
4. the second layer
5. the mapped picture at 854 x 480
6. the mapped picture at 640 x 360

Steps that would change nothing are passed over, and **the mapping itself is never dropped**. After 45 calm seconds one step comes
back; if that was too early, the next try waits twice as long. The page says what is turned down, and **Turn things down by itself**
switches it off. Without a mapping, or outside Lean Mode, none of this runs and the picture is the same bit for bit.

## The camera (experimental)

**The camera is never opened in Lean Mode, unless you allow it for mapping.** You do that on the mapping page, after a warning about
the changing stripes and the photos. The permission is never saved. It ends when a scan has finished, ten minutes after its last use,
when the mapping page is closed, or when you press **Lock it**. A notice is on the page as long as it lasts. Cameras as live pictures
in a show stay blocked.

The scan stops the show, takes the clips out of the graphics memory, shows about 35 patterns (fading, at most two changes a second)
and photographs them at about 640 x 360. It puts up with slowly drifting light. If it is stopped (Stop, BLACKOUT, a camera
error), the next scan goes on where it was, as long as the camera is still allowed and nothing has moved. It suggests outlines for walls and flat things; nothing is used until
you say so. Photos stay on the computer, and **Throw away** deletes the one that is kept.

Not in it: taking out a camera's slow creep during the scan, which the big scan can (a scan that moved is repeated).

**No camera found?** Mapping by hand does not need one. Check Windows Settings > Privacy > Camera, then the Device Manager. For Dell's
tablets of this family people report three different cures: the maker's chipset driver [1], the camera driver from the support page of
exactly that model [2], and a loose camera cable inside [3]. A USB webcam works as well; the tablet has one USB port.

## The speed test

`3 Speed test` in the zip, `lean_speed_test.cmd` in a checkout, or `entheoloom speed-test`. About ten minutes, nothing to type after the
start, a text file on the desktop at the end.

- It plays three loops it makes itself, with no mapping, 1, 4 and 12 flat surfaces, 1 and 4 curved ones, and a cut-out with soft
  edges; at 854 x 480, and at 1280 x 720 and 1920 x 1080 with the surfaces drawn small and full. The last task runs for over a minute,
  to show heat.
- For each: frame time (mean and 95th percentile), graphics time where the driver offers it, late pictures, memory, clip memory,
  processor load and clock, and one sentence: "30 fps held" or "not held". Held means at least 29.1 pictures a second and at most 2 %
  late ones.
- It stops by itself when it is far too slow or too hot, with Esc, or with two quick taps on the picture.
- **Part 2, only after a yes:** the camera's sizes, speed, delay and noise, whether its settings can be held, and one small scan with
  its time and memory. The photos are thrown away unless you ask to keep them.
- The file holds no name, no place and no picture. The temporary library and settings are deleted.

## Why it is built like this

| Known | Source | What follows |
|---|---|---|
| Three 720p Hap layers at 854 x 480: 30.2 to 30.4 fps, 95th percentile 34 ms, 3 to 6 % processor, 211 of 224 MB clip memory | measured on this tablet, in a **hidden window**, on mains ([LEAN_MODE.md](LEAN_MODE.md)) | Decoding is cheap here. Clip memory is full, so a scan needs it back. The projector's own size was never drawn. |
| 20 execution units at 200 to 850 MHz; 11.5 W for processor and graphics together | [4] | The clock under a long load decides. The speed test ends with a long task and records the clock. |
| At most 25.6 GB/s memory bandwidth for the i5-4200Y with two channels; the 4210Y is assumed to be alike, and one channel is half | [5]; the channels of this unit are unknown | Fewer pixels help both ways: 960 x 540 has a quarter of the pixels of 1920 x 1080. |
| Rear camera 8 megapixels, front 2 | [6], a listing, not Dell | A 640 x 360 picture is asked for. If only larger ones come they are averaged down as they arrive. |
| Cameras of these tablets go missing in Windows | [1] [2] [3] | Everything works without a camera. |

The older "0.210 ms per pass" micro-benchmark looks too good to plan with and was not used.

Measured in simulation on another computer, **not on the tablet**: a scan of a 1920 x 1080 picture took 36 changes instead of 45, agreed
with the full scan to 0.3 pixels (median) and 0.6 (95th percentile). Stage with three 720p loops and four surfaces, limited to four
processor threads like the tablet, needed 203 MB, and the scan added at most 80 MB to that (peak 282 MB, 310 MB while the loops loaded
again). The tablet itself was measured at 390 MB with its loops, because its graphics share the memory, so a scan there should stay
below 500 MB. Working out the shapes took under a minute with four threads at low priority.

The scan is one function (`stage/lean/cammap.py`, `scan`) with the same result as the big one in `stage/rig`, so a better one can take
its place.

Not built: a "room pack" (map, films and simple looks made on a bigger computer and copied over). It stays possible as an extra.

Sources: [1] [Dell community, Venue 11 Pro 5130](https://www.dell.com/community/Windows-10/Venue-11-Pro-5130-32bit-Camera-not-detected-in-Windows-10/td-p/4638069) ·
[2] [Dell, MIPI cameras in Windows](https://www.dell.com/support/kbdoc/en-us/000248760/laptop-mipi-camera-may-not-work-under-windows) (about newer laptops) ·
[3] [Dell community, Venue 7130](https://www.dell.com/community/en/conversations/tablets-mobile-devices/dell-venue-7130-epsa-camera-not-installed/647f79f4f4ccf8a8de81b787) ·
[4] [Notebookcheck, HD Graphics 4200](https://www.notebookcheck.net/Intel-HD-Graphics-4200.93336.0.html) ·
[5] [Intel, i5-4200Y](https://www.intel.com/content/www/us/en/products/sku/75802/intel-core-i54200y-processor-3m-cache-up-to-1-90-ghz/specifications.html) ·
[6] [productindetail.com, Venue 11 Pro 7130/7139](https://www.productindetail.com/pn/dell-venue-11-pro-7130-7139)
