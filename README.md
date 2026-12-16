# Sistine

Take the MVP-1 sport rocket apart and put it back together with your hands, right in the browser.
Your webcam tracks your hands (and your eyes, for a head-coupled 3D view) with MediaPipe; the scene
is drawn with Three.js. Everything runs locally in the browser; no video leaves your machine.

**Live:** https://therealnicolasnoel.github.io/sistine/

## Interface

- **Onboarding tour** on first visit: a demo hand performs each gesture in the live scene
  (point, grab, reassemble, menu, inspect, two-hand zoom). Replay it any time with **Tutorial**.
- **Object explorer** (left): every component grouped by section, with a dot showing whether it's seated
  or removed. Hover to highlight it in 3D; click to inspect it.
- **Inspector** (right): what the hovered, held or selected component does, its material, mass, size,
  position along the rocket and notes. With nothing selected it shows the rocket's flight figures.
  Toggle it with **Info** in the menu, the Inspector button or `i`.

## Controls

**Hands**
- Point at a part and claw your fingers to grab it. Pull it out, push / pull to move it in depth,
  open your hand to let go: it stays put.
- Bring a part back near its slot (a ghost shows where; it turns green when close) and let go: it snaps home.
- Grab with both hands to hold the whole rocket: carry, turn, tilt, and spread your hands to zoom.
- Or set Grab mode to *whole rocket* and carry and turn it with one hand; push your hand toward the
  screen to send it away, pull back to bring it closer.
- Pinch thumb and index for the marking menu: move toward an option, let go to choose.
  Undo · Home · Zoom in · Align · Display · Explode/Assemble · Info · Measure · Grab mode (sections / single parts /
  whole rocket) · Zoom out · Appearance. Zoom in and Zoom out zoom toward the spot where you pinched (up to 16×).
- Move your head to look around the rocket.

**Mouse** (works without a camera): drag a part to pull it out, drag empty space to turn,
scroll to zoom toward the cursor, right-drag for the menu.

**Keys:** `+` / `-` zoom · `g` grab mode · `i` inspector · `r` reset · `c` recentre the view on your head · `e` eye tracking on/off · `h` hide help

## Run locally

Any static file server works (camera access needs `localhost` or https):

```bash
python3 -m http.server 8000
```

then open http://localhost:8000.

## Model

`models/MVP-1/` holds the assembled rocket (`MVP-1_assembly.glb`, one node per part) and
`MVP-1_parts_manifest.json` with each part's name, section, colour and exploded offset, and
`parts_info.json` with the component descriptions and specs shown in the inspector.
The motor is a non-functional display model.
