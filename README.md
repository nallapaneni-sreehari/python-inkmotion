# InkMotion

Upload an image and get an MP4 of a pen drawing it on paper. The pen really
moves along the drawing paths: the video is not the finished picture being
revealed bit by bit.

No AI, no paid APIs. It uses OpenCV for image analysis and FFmpeg for video.

## Setup (Windows, macOS or Linux)

You need **Python 3.10+** and **FFmpeg** on your PATH (`ffmpeg -version` should work).

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Use the web studio

```bash
python -m uvicorn server.app:app --port 8000
```

Open http://localhost:8000, then:

1. Drop in an image. It is analysed straight away and the **Result** tab shows the finished drawing.
2. Change the style or sliders, then click **Analyse image** again.
3. Click **Quick preview (480p)** to watch the pen draw. You can play, pause, scrub and change the speed.
4. Choose a format and duration, then click **Render final video** and **⬇ Download MP4**.

### Kids' drawing tutorials

Choose an animal under **Start a project** and click **Create tutorial**.
The seven built-in lessons are Butterfly, Lion, Tiger, Owl, Penguin, Fish and Sea turtle.
Each starts from simple shapes and needs no image upload. Review **Lesson steps**,
set 180 to 360 seconds (default 240) and choose a format. Try 16:9 at 30 FPS.
Preview, render and download as above. Reopen the lesson under **Projects**.
Drop in a new photo to return to image analysis.

The opening shows the finished drawing. Each step includes a short English prompt,
a demonstration and a **Your turn** pause. Orange strokes in the small example
show what to add. Captions are embedded in the MP4. There is no automated voice.
Use the audio input for a recording timed to the selected length. The final
congratulations stay on screen for at least three seconds.

Under **Drawing hand**, **Auto** uses a photorealistic hand for all styles. It holds a pencil for graphite,
a brush for painting and a pen for ink. Color painting switches to the pen for its final outlines.
Choose Classic, Fair with rose nails, or Umber under **Hand style**. Each has separate, calibrated
pencil, pen and brush grips. **Shirt** works independently with every built-in or uploaded hand.
Choose cotton for a custom sleeve colour, ivory linen, or burgundy plaid flannel.
The built-in hands and fabrics use fixed AI-generated assets. No image generation runs during rendering.
You can also select the adjustable 3D hand, a photo of a real hand,
the pen only, or nothing. The 3D hand holds a pen, a pencil or a paintbrush to match the style, and you
can set its skin tone (light, medium, tan, dark) and sleeve colour.

**Your own hand photo:** use **Add a photo of your own hand**. A PNG with a transparent background works
best; a photo on a plain white, grey or green background also works. One image may hold several hands:
each becomes its own entry in the menu. The pen tip and the wrist are found automatically; a red dot
shows the tip, and you can click the picture to move it. A sleeve covers the wrist so the arm runs off
the frame. Hand photos are kept in `data/hands/` and can be used in every project. For sharp results,
the hand should be at least 600 px across (1500 px or more for 4K).

Projects are saved in `data/projects/`.

## Use the command line

```bash
python -m inkmotion photo.jpg -o drawing.mp4 --style outline --format shorts --duration 20
```

Options: `--style realistic|pencil|oil|paint|ballpoint|outline|ink|hatch|stipple|single_line`, `--detail 0..1`,
`--format landscape|shorts|square|4k`, `--duration`, `--fps`, `--audio music.mp3`,
`--watermark "text"`, `--reveal` (fade to the original at the end),
`--preview` (fast 480p), `--svg` (also save strokes as SVG and the finished drawing as PNG),
`--hand-style classic|rose|umber`, `--shirt cotton|linen|plaid`,
`--no-hand` (pen only), `--3d-hand` (adjustable hand), `--skin light|medium|tan|dark` (3D hand),
`--hand-photo hand.png` (a real hand).

In **3. Video**, edit **Final signature** (up to 60 characters) or clear it to skip signing.
The hand writes **InkScape Art Studio** by default in the bottom right after the final stroke.
Signing fits inside the chosen duration. **Show art supplies** adds an eraser, shavings and
sharpener for drawings, or a palette and brushes for oil and color paintings.
The CLI accepts `--signature "Your Name"` and `--no-supplies`. These effects apply to
video previews and exports. PNG and SVG artwork stays clean.

## Styles

| Style | Good for |
|---|---|
| **Realistic pencil** | graphite portraits: soft blended tone, pencil strokes along the form shaded to the photo, crisp details |
| **Oil painting** | brush strokes from big to small, colours from the photo, bristle texture and raised paint on linen |
| **Color painting** | digital illustration: flat colour shapes and ink lines across the scene |
| **Ballpoint pen** | blue ballpoint sketch on lined notebook paper |
| **Pencil sketch** (default) | **most natural look**: grey graphite on textured paper; shading follows hair and form and builds up in layers |
| Outline tracing | logos, cartoons, simple pictures |
| Realistic ink | **best for photos and portraits**: thick and thin pen lines plus light shading in hair, beards and shadows |
| Crosshatching | outlines plus hatch lines whose density follows the tones |
| Stippling | outlines plus dots, denser where the image is darker |
| Single line (experimental) | one continuous line; the pen never lifts |

**Tips:** use a sharp photo, at least 1000 px on the long side: the drawing can only be as detailed as the photo.
Realistic pencil, oil and color painting use 15,000–45,000 strokes: give them 40–90 s,
and expect analysing to take up to a minute and a 1080p render about one second per second of video.
If a photo looks too busy, lower **Detail** or raise **Min. stroke length**.
If lines are missing, raise **Detail**.

InkMotion uses OpenCV GrabCut to estimate the main subject. It draws that area from the top down,
then works through the background from the bottom up. If the image has no clear foreground, the
whole scene is drawn from top to bottom. This is a visual estimate, so busy backgrounds and tightly
cropped subjects can be hard to separate. Each style keeps its usual stroke types.

In oil and color painting, a substantial background gets the second half of the video. A simple
background gets less time so the hand can spend longer on the subject.

## Samples

`python samples/make_samples.py` creates four test images in `samples/input/`:
geometric shapes, a cartoon, a cat and a portrait (the cat and portrait are
public-domain photos that come with scikit-image).
The finished videos are in `samples/output/`, all 1920×1080 except `cartoon_shorts.mp4`.

## Tests

```bash
python -m pytest -q tests
```

## How it works

```
image ─► load (transparent areas become white) ─► resize for analysis
      ─► grayscale, noise reduction, contrast boost
      ─► sketch line map: difference of Gaussians (pencil-sketch filter), ink lines filled solid
      ─► thin to 1-pixel centre lines, keeping each line's thickness (each line is traced once)
      ─► trace into connected polylines, join touching ends, smooth into curves
      ─► pen pressure: width follows the line thickness in the image, tapered ends
      ─► sort into outline / inner / detail by length
      ─► shading (ink / hatch): short hand-drawn hatch strokes over dark areas;
         a smooth backdrop touching the image border is left as blank paper
      ─► stippling: dots, denser where the image is darker
      ─► oil / color painting / realistic pencil (inkmotion/paint.py): painterly rendering after
         Hertzmann 1998 - layers of curved brush strokes from big to small, each stroke coloured
         from the photo and placed only where the canvas still differs from it; graphite uses darken blending so strokes settle at the photo's tone
      ─► pencil: shading strokes follow the image's direction field (structure tensor)
         in up to 6 layers set by the subject's own tones; strokes are partly see-through,
         build up where they overlap and pick up the paper grain; a pencil is drawn instead of a pen
      ─► drawing order: subject downwards, then background upwards, with local outlines and shading
         within each group the pen goes to the nearest stroke next
      ─► timeline: spreads the strokes across the requested duration
         (pen-up travel, short pauses, ease in/out on each stroke)
      ─► frames: ink is added only where the pen has passed; the drawing hand and its shadow are drawn on top
         (inkmotion/hand.py: a right hand built from lit 3D shapes, turning as if the arm pivots at
         the elbow, lifting with the pen, its shadow touching the paper at the tip)
      ─► frames are streamed to FFmpeg as they are made ─► H.264 MP4 (AAC if music is added)
```

| Path | What it does |
|---|---|
| `inkmotion/config.py` | `DrawConfig` (analysis settings) and `VideoConfig` (video settings) |
| `inkmotion/strokes.py` | image loading, preprocessing, line extraction, tracing, styles, SVG output |
| `inkmotion/paint.py` | brush engine (painterly strokes) and the realistic pencil, oil, color painting and ballpoint styles |
| `inkmotion/order.py` | drawing order |
| `inkmotion/hand.py` | the drawing hand: built once per size from shaded 3D shapes, placed in each frame |
| `inkmotion/handphoto.py` | hand photos: cut-out, finding the pen tip and wrist, sleeve |
| `inkmotion/render.py` | timeline, paper, pen, frame rendering, FFmpeg encoding, cancelling |
| `inkmotion/__main__.py` | command line |
| `server/app.py` | REST API (FastAPI) and the web page |
| `server/jobs.py` | render queue (one background worker; jobs can be cancelled) |
| `server/storage.py` | project files on disk; one class, so S3 could replace it later |
| `web/` | the studio page: plain HTML, CSS and JavaScript |

The engine (`inkmotion/`) does not depend on the web server.

**Caching:** strokes are saved as `strokes_<settings-hash>.json`. Changing only
video settings (format, duration, colour…) reuses them, so the image is not analysed again.

### API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/projects` | upload an image (multipart `image`) and create a project |
| GET | `/api/projects` · `/api/projects/{id}` | list projects · one project |
| DELETE | `/api/projects/{id}` | delete a project |
| POST | `/api/projects/{id}/process` | analyse into strokes (JSON body: drawing settings) |
| GET | `/api/projects/{id}/strokes` | stroke data as JSON |
| POST | `/api/projects/{id}/audio` | add background music |
| POST | `/api/tutorials/{key}` | create a ready-to-render lesson using a key from `/api/options` |
| POST | `/api/projects/{id}/preview` · `/render` | start a 480p preview · final video job |
| GET · POST | `/api/hands` | list hand photos · upload an image (one entry per hand found) |
| GET | `/api/hands/{id}/image` | the cut-out hand (PNG) |
| POST · DELETE | `/api/hands/{id}/tip` · `/api/hands/{id}` | move the pen tip `{x, y}` · delete a hand photo |
| GET | `/api/jobs/{id}` · POST `/api/jobs/{id}/cancel` | job status (`pending`, `rendering`, `completed`, `failed`, `cancelled`) · cancel a job |
| GET | `/api/projects/{id}/export` | download the finished MP4 |

## Not built yet

These parts of the project plan are left for later:
- cropping in the browser
- paper texture images (the paper is generated) and drawing sound effects
- start and end frame trimming
- AI-assisted features (Phase 4)
