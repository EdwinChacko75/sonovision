## e6_scale_network failed Nov 26 17:54 (exit 1)

Command: `python -m bench.run segthy --data-root /data --cases all --label-source network        --test-fracs 0.35,0.65 --buffers 0,2,5,10 --test-len 6 --n-train 30 --seeds 0        --methods nearest,idw --out results/e6_scale_network      && python -m analysis.summarize results/e6_scale_network > results/E6_SCALE_SUMMARY.md`

```
005_P2_2_right_start_38_buffer_2 idw seed None: 22.983 dB, SSIM 0.6633, 0.2s
005_P2_2_right_start_38_buffer_5 label transfer Dice: 0.2957692796340999
005_P2_2_right_start_38_buffer_5 nearest seed None: 21.359 dB, SSIM 0.5610, 0.2s
005_P2_2_right_start_38_buffer_5 idw seed None: 22.116 dB, SSIM 0.5779, 0.2s
005_P2_2_right_start_38_buffer_10 label transfer Dice: 0.020654044750430294
005_P2_2_right_start_38_buffer_10 nearest seed None: 19.950 dB, SSIM 0.4831, 0.5s
005_P2_2_right_start_38_buffer_10 idw seed None: 20.285 dB, SSIM 0.4892, 0.5s
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/work/bench/run.py", line 273, in <module>
    main()
  File "/work/bench/run.py", line 233, in main
    full, _ = load_case(case, source=args.label_source)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/bench/segthy.py", line 119, in load_case
    us, lab, s = load_volumes(case, source, downsample)  # s = voxel size in mm (isotropic)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/bench/segthy.py", line 100, in load_volumes
    us_path, lab_path = _files(source, case)
                        ^^^^^^^^^^^^^^^^^^^^
  File "/work/bench/segthy.py", line 61, in _files
    us = next((root / "US").glob(f"{case}_US.nii*"), None) or next((root / "US").glob(f"{case}*.nii*"))
                                                              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
StopIteration
```

## e8_segmentation failed Nov 26 17:55 (exit 1)

Command: `python -m bench.segment2d --out results/e8_segmentation`

```
test scans: 32 (expert labels, 16 other volunteers)
  loaded 1/234 training scans
  loaded 21/234 training scans
  loaded 41/234 training scans
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/work/bench/segment2d.py", line 329, in <module>
    main()
  File "/work/bench/segment2d.py", line 184, in main
    images, masks, _ = frames_of(case, "network")
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/bench/segment2d.py", line 52, in frames_of
    sweep, _ = load_case(case, source=source)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/bench/segthy.py", line 119, in load_case
    us, lab, s = load_volumes(case, source, downsample)  # s = voxel size in mm (isotropic)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/bench/segthy.py", line 100, in load_volumes
    us_path, lab_path = _files(source, case)
                        ^^^^^^^^^^^^^^^^^^^^
  File "/work/bench/segthy.py", line 61, in _files
    us = next((root / "US").glob(f"{case}_US.nii*"), None) or next((root / "US").glob(f"{case}*.nii*"))
                                                              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
StopIteration
```

