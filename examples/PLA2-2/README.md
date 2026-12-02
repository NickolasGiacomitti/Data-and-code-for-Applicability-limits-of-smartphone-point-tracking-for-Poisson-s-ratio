# Example: test PLA2-2

The 13 images of test PLA2-2 (PLA specimen 2, test 2; files `PVT2_2` in `data/`), as recorded by the smartphone (POCO X7 Pro, 8192 × 6144 px, 150 mm, settings of Table 3 of the article). The pixel data are unchanged; only the GPS block of the EXIF metadata was removed.

Track the sequence:

```
python tracking/track_four_points.py examples/PLA2-2/images --output examples/PLA2-2/my_reading.csv --calibration-mm 24
```

On the first image, click the two ends of the horizontal arm of the cross marker, then the two ends of the vertical arm, then two points 24.0 mm apart for the scale (Section 2.3 of the article). Press Enter after each pair.

Compare your file with the three readings of the article, `data/FinalAnalisys/PVT/PVT2_2 R1.csv` to `R3.csv`. They will not be identical: each reading depends on where the points were clicked, which is why the article tracks every test three times (pseudo-replicates, Section 3.4).

To obtain Poisson's ratio from your reading, add it to `data/FinalAnalisys/PVT/` with the name pattern of the other readings and run the analysis in `code/`, or follow the steps under "Using the code on your own tests" in the main README.
