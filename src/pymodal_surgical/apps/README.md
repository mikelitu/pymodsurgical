# User applications

This section refers to the different user applications available in this library.

## Installation

To use the applications you will need some additional dependencies that are included in the [apps] dependencies. For this make sure to install them by calling:

```sh
pip install "./dist/pymodal_surgical-0.1.0.tar.gz[apps]"
```

This will install [pygame](https://www.pygame.org/news), necessary for *Interactive Demo* application, and [PySide6](https://pypi.org/project/PySide6/), necessary for *Video Analysis*.

## Video Analysis


This applications is the main application to generate mode shapes and configuration files for the rest of the applications. Unlike the other applications it requires from *Qt6.6.2*, I recommend using the [qt installer](https://download.qt.io/official_releases/online_installers/). You will need to add the *QtMultimedia* extension to launch the video reproductor for the app. 

To launch the application, there are no flags for this user application.    

```sh
python -m pymodal_surgical.apps.video_analysis
```

You can check the source code at [video_analysis](video_analysis).

## Force Estimator

This application estimates the constraint force needed to translate the pixel grid between consecutive frames of a video. It reads a single *.json* configuration file with two entries:

* **mode_shape_config**: This configuration contains the video path of the cyclic motion for the calculation of the mode shapes. If the mode shapes were previously saved (`"save_mode_shapes": true`, default `false`) in `results/<video-name>/mode_shapes`, the application will use the cached directory to calculate the forces. You can generate this config file using the *Video Analyser* application.

* **force_estimation_config**: This configuration contains the video to analyse (`video_path`, `video_type`, `fps`) and:
    * `mode`: `"simple"` (a single force vector averaged over the ROI per frame pair) or `"texture"` (a force vector for each pixel in the ROI).
    * `start` / `end`: frame range to analyse (`end: 0` means the end of the video).
    * `pixels` (optional): ROI as `[[row_start, row_end], [col_start, col_end]]`. If missing, the ROI is selected interactively on the first frame.
    * `save_force` (optional, only in `"texture"` mode): directory where the force video is saved.

The command will be:

```sh
python -m pymodal_surgical.apps.force_estimator --config <path-to-config-file> [--start N] [--end N] [--output-dir results/forces] [--plot]
```

The estimated forces are saved as a *.npy* file in `--output-dir`. `--plot` shows the normalized force over time and is only available in `"simple"` mode. See [examples/heart_beating_force.json](../../../examples/heart_beating_force.json) for an example configuration.

You can check the source code at [force_estimator](force_estimator).

## Interactive Demo

This applications allows to create single image interactive demo, that can be controlled using either the mouse or a haptic device (*Touch X*). The simulation provides at the moment a single pixel direct manipulation and an *ODE Euler Solver* to handle the transition to resting state after a force is applied. The application contains the following flags:

* **config**: This is a *.json* file that contains all the variables to initiate the interactive demo. There is no *ModeShapeCalculator* integration at the moment so it would not load the data from a cached directory. This file can be manually created or generated using with the *Video Analysis* application available for this package.

```sh
python -m pymodal_surgical.apps.interactive_demo --config <path-to-config-file>
```

You can check the source code at [interactive_demo](interactive_demo).

