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
