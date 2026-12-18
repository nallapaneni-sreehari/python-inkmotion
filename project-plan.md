# InkMotion – AI-Assisted Image-to-Drawing Video Studio

## 1. Project Overview

Build a web application using Python that converts uploaded images into animated pen-and-ink drawing videos.

The primary objective is to create a tool for producing YouTube drawing videos and YouTube Shorts without physically drawing anything.

A user uploads an image, configures the drawing style and video settings, and the application generates a video showing a virtual pen progressively recreating the uploaded image on a blank sheet of paper.

**Core concept:**

Input image → Image analysis → Stroke extraction → Stroke ordering → Pen animation → Video rendering → MP4 export.

The output should resemble an actual person drawing with a pen, not simply an image gradually appearing on the screen.

## 2. Product Vision

The application should function as a lightweight drawing-animation production studio.

It should support:
- Portraits.
- Human figures.
- Animals.
- Cartoon characters.
- Buildings and architecture.
- Objects.
- Logos and illustrations.
- General black-and-white artwork.

The most important requirement is preserving the original image's geometry, proportions, and recognizable features.

The drawing should reproduce the same shapes as the input image.

Do not use generative AI to redraw or reinterpret the original image in the initial version. The first version must focus on deterministic image processing and stroke animation.

## 3. Technology Stack

Use the following architecture.

### Frontend
- Angular (standalone architecture) or React.
- Tailwind CSS.
- Responsive interface.
- Dark mode.
- Drawing preview with real-time playback controls.
- Image upload and configuration interface.

### Backend
- Python 3.12+.
- FastAPI.
- OpenCV.
- NumPy.
- scikit-image.
- Pillow.
- SVG path processing.
- CairoSVG or an equivalent vector-rendering library.
- FFmpeg for video encoding.

### Storage
- Local filesystem for initial development.
- Design storage abstraction to support S3-compatible storage later.

### Processing
- CPU-based processing initially.
- Optional GPU acceleration for computationally intensive operations.
- Background job processing for long-running video generation.

Avoid introducing unnecessary infrastructure in the MVP.

## 4. Core Functional Requirements

### 4.1 Image Upload

Allow users to upload:
- PNG.
- JPG/JPEG.
- WEBP.

Requirements:
- Validate image format.
- Validate file size.
- Handle transparency.
- Allow image cropping.
- Preserve aspect ratio.
- Allow resizing to the selected output resolution.
- Display original image preview.

### 4.2 Image Preprocessing

Create a preprocessing pipeline using OpenCV.

Operations should include:

1. Convert the image to grayscale.
2. Apply noise reduction.
3. Improve contrast.
4. Apply edge detection.
5. Identify contours.
6. Extract important visual structures.
7. Remove unwanted noise and isolated pixels.
8. Simplify paths without significantly altering the original geometry.

Support configurable parameters such as:
- Edge detection sensitivity.
- Noise reduction.
- Minimum contour size.
- Line simplification tolerance.
- Contrast.
- Detail preservation.

The preprocessing stage should generate a clean representation of the input image suitable for drawing animation.

### 4.3 Stroke Extraction

Convert extracted contours and lines into drawable paths.

Each stroke should contain:

- Unique stroke ID.
- Starting coordinate.
- Ending coordinate.
- Ordered intermediate points.
- Stroke length.
- Stroke thickness.
- Drawing priority.
- Associated visual region.

Represent strokes using SVG paths or an equivalent vector representation.

The system must distinguish between:
- Outer contours.
- Inner contours.
- Fine details.
- Shading strokes.

Do not simply treat every detected edge as an independent drawing stroke without considering connectivity.

### 4.4 Stroke Ordering Engine

This is one of the most important components.

The application should determine an appropriate drawing sequence.

Suggested ordering:
1. Main structural outlines.
2. Large internal shapes.
3. Secondary details.
4. Fine details.
5. Shading and texture.

Implement a configurable stroke-ordering algorithm.

Consider:
- Stroke length.
- Spatial proximity.
- Connected components.
- Region priority.
- Direction of movement.
- Avoiding unnecessary pen travel.

The goal is to make the drawing process look natural rather than random.

### 4.5 Pen Animation Engine

Create an animation engine that simulates a real pen drawing the extracted strokes.

Requirements:

- Display a blank white canvas.
- Animate the pen moving along the stroke coordinates.
- Reveal each stroke progressively.
- Show a moving pen tip.
- Support configurable drawing speed.
- Simulate natural pauses between strokes.
- Support variable line thickness.
- Optionally simulate slight pen pressure variations.
- Support smooth transitions between strokes.
- Avoid revealing strokes before the pen reaches them.

The drawing engine must animate actual paths rather than progressively reveal the final image.

### 4.6 Drawing Styles

Implement the following styles as separate rendering strategies.

**Style 1: Outline Tracing**
- Reproduce the input image's contours.
- Prioritize geometric accuracy.
- Use black ink on white paper.
- Suitable for logos, cartoons and simple images.

**Style 2: Realistic Ink Drawing**
- Preserve fine details.
- Include inner contours.
- Use varied stroke thickness.
- Produce a more artistic appearance.

**Style 3: Crosshatching**
- Generate intersecting lines for shading.
- Use line density to represent darker regions.
- Avoid excessive noise.

**Style 4: Single-Line Art**
- Connect paths where possible.
- Minimize pen lifts.
- Produce minimalist continuous-line illustrations.

**Style 5: Stippling**
- Use dots to represent shading and tonal variations.
- Control dot density according to image brightness.

Each style should have independent configuration parameters.

Prioritize Outline Tracing for the MVP.

### 4.7 Drawing Preview

Users should be able to preview the drawing before exporting.

Playback controls:
- Play.
- Pause.
- Restart.
- Playback speed.
- Timeline scrubbing.
- Frame preview.

Display:
- Original image.
- Processed outline.
- Final drawing.
- Animated drawing.

Allow users to compare the original image with the final drawing.

### 4.8 Video Export

Export the completed animation as MP4.

Initial output requirements:
- 1080p.
- 30 FPS.
- H.264 encoding.
- AAC audio support.
- Configurable duration.
- Configurable aspect ratio.

Supported aspect ratios:

| Format | Resolution |
|---|---|
| YouTube landscape | 1920 × 1080 |
| YouTube Shorts | 1080 × 1920 |
| Square | 1080 × 1080 |
| 4K landscape | 3840 × 2160 |

The system should support:
- White paper background.
- Optional paper texture.
- Optional drawing sound effects.
- Optional background music.
- Optional watermark.
- Configurable start and end frames.

The animation duration should be configurable independently of drawing complexity.

The renderer should distribute stroke timing intelligently across the requested duration.

## 5. Application UI

Build a professional drawing studio interface.

### Dashboard

Display:
- Create new drawing.
- Recent projects.
- Generated videos.
- Processing jobs.
- Project status.

### Drawing Studio

Suggested layout:

**Left sidebar**
- Image upload.
- Drawing style.
- Image processing settings.
- Stroke settings.
- Video settings.

**Main workspace**
- Drawing preview canvas.
- Original image preview.
- Processed outline preview.
- Animation playback.

**Right sidebar**
- Drawing parameters.
- Stroke count.
- Estimated rendering time.
- Export settings.

### Export Settings

Users should configure:
- Resolution.
- FPS.
- Aspect ratio.
- Video duration.
- Background.
- Audio.
- Output format.

Include an export progress indicator.

## 6. Backend Architecture

Use modular Python packages.

Suggested structure:

    backend/
      app/
        main.py
        api/
          upload.py
          projects.py
          processing.py
          rendering.py
          exports.py

        core/
          config.py
          exceptions.py

        services/
          image_loader.py
          image_preprocessor.py
          edge_detector.py
          contour_extractor.py
          stroke_extractor.py
          stroke_orderer.py
          drawing_engine.py
          video_renderer.py

        models/
          project.py
          drawing_config.py
          stroke.py
          render_job.py

        schemas/
          project.py
          drawing.py
          export.py

        workers/
          render_worker.py

        storage/
          local_storage.py

      tests/
      requirements.txt

Each service should have a clearly defined responsibility.

Do not place all image-processing and animation logic inside API route handlers.

## 7. Processing Pipeline

Implement the following pipeline:

    Uploaded Image
          |
          v
    Image Validation
          |
          v
    Image Preprocessing
          |
          v
    Edge Detection
          |
          v
    Contour Extraction
          |
          v
    Stroke Generation
          |
          v
    Stroke Simplification
          |
          v
    Stroke Classification
          |
          v
    Stroke Ordering
          |
          v
    Animation Timeline
          |
          v
    Frame Generation
          |
          v
    FFmpeg Encoding
          |
          v
    Final MP4

Persist intermediate processing results so that changing animation speed does not require repeating image analysis.

## 8. API Design

Implement REST APIs.

Suggested endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /api/images/upload | Upload image |
| POST | /api/projects | Create project |
| GET | /api/projects | List projects |
| GET | /api/projects/{id} | Project details |
| POST | /api/projects/{id}/process | Start image processing |
| GET | /api/projects/{id}/strokes | Retrieve extracted strokes |
| POST | /api/projects/{id}/preview | Generate preview |
| POST | /api/projects/{id}/render | Start video rendering |
| GET | /api/jobs/{id} | Job status |
| GET | /api/projects/{id}/export | Download completed video |

Long-running tasks must run asynchronously.

Provide job states:
- Pending.
- Processing.
- Rendering.
- Completed.
- Failed.

Expose meaningful error messages and processing progress.

## 9. Performance Requirements

The application should be designed to handle images with varying complexity.

Important considerations:
- Avoid excessive memory allocation.
- Cache processed contours and stroke data.
- Avoid recomputing image analysis when only animation settings change.
- Generate preview videos at lower resolution.
- Generate final videos only after the user requests export.
- Process frames in batches.
- Release temporary image and frame data when no longer needed.
- Avoid keeping all uncompressed video frames in RAM.

Support cancellation of rendering jobs.

## 10. Development Milestones

### Phase 1: Functional MVP

Build:
- Image upload.
- Grayscale conversion.
- Edge detection.
- Contour extraction.
- SVG path generation.
- Basic stroke ordering.
- Pen animation.
- MP4 export.

Acceptance criteria:

A user can upload a simple image and download a video showing a virtual pen tracing its recognizable outlines.

This phase must work without external AI APIs.

### Phase 2: Improved Drawing Engine

Add:
- Better contour classification.
- Intelligent stroke ordering.
- Fine-detail extraction.
- Variable stroke thickness.
- Natural pen movement.
- Crosshatching.
- Improved shading.
- Multiple drawing styles.

Acceptance criteria:

The output should resemble an actual ink illustration rather than a basic edge-tracing animation.

### Phase 3: Production Studio

Add:
- Project management.
- Reusable configurations.
- Multiple resolutions.
- YouTube Shorts format.
- Audio support.
- Paper textures.
- Watermarks.
- Render queue.
- Download management.

### Phase 4: Advanced Intelligence

Explore optional AI-assisted functionality:
- Semantic image segmentation.
- Foreground/background separation.
- Object-aware drawing order.
- Intelligent shading generation.
- Improved artistic stroke planning.

AI must enhance the drawing process without silently changing the identity or geometry of the uploaded subject.

## 11. Engineering Guidelines

1. Prioritize correctness over visual gimmicks.
2. Keep the drawing engine independent of the web framework.
3. Use reusable and testable Python services.
4. Use type hints and clear interfaces.
5. Add unit tests for image processing and stroke generation.
6. Add integration tests for video generation.
7. Use deterministic processing wherever possible.
8. Do not introduce paid APIs into the MVP.
9. Avoid unnecessary microservices.
10. Use FFmpeg rather than implementing a custom video encoder.

Most importantly, do not fake the drawing animation by simply revealing an already-rendered image.

The virtual pen must actually travel along the generated drawing paths.

## 12. First Implementation Task

Start by building a standalone Python drawing engine before developing the complete web application.

Create a small working prototype that:

1. Accepts an image path.
2. Extracts its outlines.
3. Converts contours into ordered SVG paths.
4. Animates those paths progressively.
5. Displays a moving pen tip.
6. Exports an MP4 video.

Use a few test images:
- Simple geometric shapes.
- A cartoon character.
- An animal.
- A human portrait.

Evaluate the output on all four images.

Do not proceed to the complete web UI until the standalone drawing engine produces acceptable results.

Deliver:
- Working Python source code.
- requirements.txt.
- Example input images or test-image instructions.
- Generated sample videos.
- Clear setup instructions.
- Architecture documentation.

## 13. Definition of Success

The finished product should allow someone with no drawing skills to upload an image and produce a visually convincing video of that image being drawn by an animated ink pen.

The final output should be suitable for publishing directly to YouTube and YouTube Shorts.

**The core differentiator is not image-to-image conversion. It is image-to-drawing-process reconstruction.**