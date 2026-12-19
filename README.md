# CoordLabeler

A lightweight image coordinate annotation tool for building ML training datasets.  
Built with **SDL3**, **Dear ImGui** (docking branch), and **stb_image**.

---

after making changes

Delete the CMake cache and related files: Remove the CMakeCache.txt file and the CMakeFiles/ directory. This clears the old configuration that contains the incorrect paths:
bash
rm CMakeCache.txt
rm -r CMakeFiles/

or remove the build file and redo cmake
or create another build folder and cmake

## Features

- Load images via drag & drop or the **Open Files** dialog
- Click to place labeled coordinate points on any image
- Multiple color-coded label classes (add / delete / reassign freely)
- Pan with **Space + drag** or **middle-mouse drag**
- Zoom toward cursor with **scroll wheel**
- Right-click any point to delete it; right-click list entry to reassign
- Navigate between images with **← →** arrow keys
- Export the full annotation set as **JSON** or **CSV**
- Dockable panel layout — rearrange to your liking; layout is saved in `coordlabeler.ini`
- CLI: pass image paths as arguments to pre-load them

---

## Build

Requires **CMake ≥ 3.20** and a C++17 compiler (MSVC 2019+, GCC 11+, Clang 13+).  
Everything else (SDL3, ImGui, stb) is fetched automatically.

```bash
git clone <this-repo>
cd coordlabeler

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

The binary will be at `build/CoordLabeler` (or `build/Release/CoordLabeler.exe` on Windows).

---

## Controls

| Action                      | Input                          |
| --------------------------- | ------------------------------ |
| Add point                   | Left-click on canvas           |
| Select point                | Left-click existing point      |
| Delete point (under cursor) | Right-click on canvas          |
| Delete selected point       | `Delete` / `Backspace`         |
| Pan                         | `Space` + drag or Middle-mouse |
| Zoom                        | Scroll wheel (toward cursor)   |
| Fit image to canvas         | `F`                            |
| Next / Previous image       | `→` / `←`                      |
| Switch active class (1–8)   | Number keys `1` – `8`          |
| Reassign point class        | Right-click point in list      |

---

## Export Formats

### JSON (`annotations.json`)

```json
{
	"classes": ["eye", "nose", "mouth"],
	"images": [
		{
			"file": "face01.jpg",
			"width": 1920,
			"height": 1080,
			"points": [
				{ "x": 312.0, "y": 215.5, "class": "eye" },
				{ "x": 487.0, "y": 215.5, "class": "eye" }
			]
		}
	]
}
```

### CSV (`annotations.csv`)

```
file,width,height,x,y,class
face01.jpg,1920,1080,312.0,215.5,eye
face01.jpg,1920,1080,487.0,215.5,eye
```

All coordinates are in **image-space pixels** with the origin at the top-left corner.

---

## Notes

- Window layout is persisted in `coordlabeler.ini` (auto-created next to the binary)
- Annotations are held in memory — **export before closing**
- Supported formats: JPEG, PNG, BMP, TGA, GIF


## DroneShow browser edition

The current source includes the DroneShow image-to-drone processing pipeline. The browser edition shares the C++ algorithm implementation in `pipeline.hpp` with the SDL3 desktop application; it uses Emscripten/WebAssembly in a Web Worker instead of the native SDL3 window. The existing desktop CMake build is unchanged.

### Build the web edition

With Emscripten SDK 4.0.10 activated (the build script also installs that version if needed):

```bash
bash web/build.sh
python -m http.server 8000 --directory web/dist
```

Visit http://localhost:8000. Vercel builds the same frontend using `vercel.json`.

### Built-in example

Select **Try mascot demo** to load 12 procedurally generated animation frames of an original electric creature. Choose **Run full pipeline** to convert the example to drone coordinates, or **Play** to preview the movement. The example uses a limited, high-contrast color palette and does not require a file upload. Clear the current media before loading it.

### Browser edition features and limits

- Image and browser-decodable video input, with video sampled at 12 frames/s; animated GIF uses ImageDecoder when supported.
- Shared C++ Sobel edge detection, region segmentation, drone budget planning, persistent identities, temporal processing, and coordinate/color output.
- Frame navigation, pan/zoom, region and edge overlays, drone selection, render styles and onion skin preview.
- CSV instructions, PNG stills, and real-time WebM recording where MediaRecorder supports it.
- All media is processed locally. No files are uploaded.
- Browser memory is limited to 240 frames, 4 megapixels per image, and 32 megapixels in total. Video may be resized or trimmed to fit; its import status reports this. Unsupported codecs and full FFmpeg/MP4 export remain desktop-only.
- Image-space spacing is not physical flight-safety validation.

### Test the shared browser engine natively

```bash
g++ -std=c++17 -O2 tests/web_engine_test.cpp -o web_engine_test
./web_engine_test
```
