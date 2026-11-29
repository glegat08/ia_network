# ia_network

Live hand gesture recognition from a webcam: fist, 1 to 4 fingers and open hand.
OpenCV isolates the hand, a hand-written MLP (no `cv::ml`) recognizes the gesture.

## 1. Install OpenCV first

OpenCV is not in the repository. Run this once after cloning, from the repository folder:

```powershell
powershell -ExecutionPolicy Bypass -File setup_opencv.ps1
```

It downloads the prebuilt OpenCV 5.1.0 for Windows (about 200 MB), checks its SHA-256 and extracts it into `external/opencv`.
The project does not compile without it.

## 2. Build

- Visual Studio 2026 (toolset v145), C++20
- open `ia_network.sln`, choose `Release` / `x64`, build

The OpenCV DLL is copied next to the exe after each build.

## 3. Run

Start the program from Visual Studio (F5): the trained network `model.bin` is read from the project folder.

1. keep the green box empty for one second while the background is learned
2. put your hand in the box, fingers up, the bottom of the box at your wrist
3. for 1 to 4 fingers, keep the thumb folded

| Key | Action |
|---|---|
| `B` | learns the background again (box empty) |
| `Escape` | quits |

## Training (optional)

`model.bin` is already trained, the dataset is only needed to train again.

1. download the Kaggle dataset [Fingers](https://www.kaggle.com/datasets/koryakinp/fingers)
2. extract it so that the images are in `external/fingers/train` and `external/fingers/test`
3. run `ia_network.exe train` (in Visual Studio: project properties > Debugging > Command Arguments = `train`)

Training takes about one minute and overwrites `model.bin`.

## AI assistance

I used an AI assistant on this project, mainly to help write the code and to understand the logic and the functions it uses.
