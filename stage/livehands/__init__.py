"""Live hands: a webcam (or a phone that Windows offers as one) sees your hands, and the hands on the wall do what yours do.

    track      finds two hands in a picture: 21 points each, in space, left or right (OpenCV runs the two networks of MediaPipe's hand landmarker; no other package)
    model      the one model file: where it is, its checksum, the command that fetches it
    apart      the tracker, the pose and the gestures in a process of their own, so that the show never waits for them
    retarget   from 21 points to the pose of the drawn hand: every finger bone, the thumb, fingertips that touch, and which way the palm looks
    smooth     smoothing without lag
    gesture    what a hand shows, in words: open, fist, point, pinch, and mudras; and a push of the palm
    moves      a movement as numbers: recorded, played as a loop
    camera     one camera, shared with a camera source that plays it, given up for the wall scan
    desk       all of it together, once a frame for the engine; the commands and who may give them; the words for the panel and the AI helpers
    drive      the only place that touches stage.mapping.hands

No picture is kept, written or sent. Only numbers leave the tracker; the small live view goes to a browser on this computer alone."""
