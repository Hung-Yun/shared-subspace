# Sensory processing record

This record describes how the original study files relate to the processing steps. The session-specific inputs, recordings, and synchronization implementation are separate from this repository. The [workflow guide](README.md) gives the current commands and settings. Counts and file comparisons below were checked against the files present on 10 November 2026; earlier processing dates are retained from the previous notes and are not a recovered command history.

## Choices recorded during preparation

1. `sessions.csv` supplied the patient, EMU recording number, and task. `update_ns5_path.py` located NSP-2 files and wrote `sessions_ns5path.csv`. The path finder and video configuration generator excluded `YEX` and `YEW`; no rationale for these exclusions is retained here.
2. A YAML configuration was generated for each eligible video session. The original notes identify camera `18486638` as showing the patient's full body, which motivated its use for motion extraction. The video-sync camera list calls this camera B1.
3. `run_video_sync_configs.sh` synchronized the camera recordings with neural-recording metadata and attached `RoomMic2` audio. The retained configurations point to `/home/hungyun/wrangell/hungyunlu/videos/<session>`; the motion batch originally read a local `videos/<session>` folder. The records do not establish whether these locations were linked, copied, or otherwise mounted together.
4. `get_motion_energy.sh` invoked `motion-energy/video_motion_analysis.py` for whole-frame Farneback optical flow. The expected video path was `<session>/18486638/stitched_18486638.mp4`; results were written to `energy/<session>_motion_energy.csv`. No ROI was supplied. The original batch explicitly skipped `YFB_0044_pursuit`, although that session's output is present; the reason for the skip and its separate extraction command were not recorded.
5. Acoustic extraction was a separate Python step, using `RoomMic1` directly from NSP-2 and the saved neural bin starts. The retained bin-time arrays start at zero with 100 ms spacing. Their original export command is not present in this folder. Each acoustic value is the RMS after removing the mean within that bin.
6. Task names in energy filenames were normalized to lowercase after extraction. The original acoustic batch formed filenames from the capitalized `Task` column; the retained outputs have lowercase task names. The exact rename invocation is not recorded. The current acoustic batch writes lowercase task names directly.
7. The energy files were made available under the repository's `data/sensory_inputs/motion-energy/` and `data/sensory_inputs/acoustic-energy/` folders. The retained copies match exactly, but no transfer command is saved here.

## Retained outputs

| Item | Count | What it establishes |
| --- | ---: | --- |
| Rows in `sessions.csv` | 29 | Listed sessions, including sessions without usable paths. |
| Populated NS5 paths | 20 | Recording paths recorded in `sessions_ns5path.csv`; source availability has not been rechecked on the server. |
| Video YAML configurations | 20 | Configured video sessions. |
| Neural bin-time arrays | 29 | Saved input grids for acoustic extraction. |
| Motion CSVs | 12 | Saved full-frame motion measurements. |
| Acoustic NPY arrays | 19 | Saved microphone RMS measurements; all shapes match their corresponding bin-time arrays. |
| Missing-video markers | 4 | Explicit records that synchronization found no corresponding videos for those runs. |

The eight configured sessions without motion CSVs are `YEY_0072_podcast`, `YEY_0090_pursuit`, `YEZ_0039_rotations`, `YEZ_0040_podcast`, `YEZ_0046_pursuit`, `YFA_0090_pursuit`, `YFA_0092_podcast`, and `YFA_0125_rotations`. The four marker files belong to `YEY_0090_pursuit`, `YFA_0090_pursuit`, `YFA_0092_podcast`, and `YFA_0125_rotations`; the absence of the other four outputs does not by itself establish a cause. Among configured sessions, `YFF_0016_podcast` lacks an acoustic array.

The copied `videos/` folder retains timestamp JSON files and the markers, without MP4 recordings. This allows an inventory of processing records but does not establish frame-level timing or video completeness.

## Supporting files

`video-sync/` contains the synchronization source, its upstream documentation, and local changes in `pyvideosync/main.py` and `pyvideosync/data_pool.py`. `motion-energy/` contains the optical-flow extraction and plotting implementation and its own dependency files. The batch uses the parent folder's `pyproject.toml` and `uv.lock`; the nested motion project's environment is a separate specification.

Session CSVs, recording paths, configuration files, and camera metadata describe the original recordings. The small reviewer example should use its pseudonymous session metadata and selected derived measurements, rather than including this complete source-recording inventory.
