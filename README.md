# Computer vision experiments

| Example | Focus |
|---|---|
| [Vehicle counter](Car-Counter.py) | YOLO detections and SORT tracking across video frames |
| [PPE detector](PPEDetection.py) | Object detection and annotation |
| [Face anonymizer](face%20anonymiser.py) | Obscuring face regions in images or video |

Start with the vehicle counter. Inspect the relative video, mask, overlay and model paths and supply your own licensed inputs. The script uses OpenCV, NumPy, Ultralytics, cvzone and [SORT](sort.py). Review the tracker dependencies before running `python Car-Counter.py`.

These are exploratory scripts with local asset assumptions. Check counts against manually labeled crossings before reporting a rate. Use consented imagery for face processing.
