# Simulator_MScThesis

<!-- PROJECT SHIELDS -->
<!--
*** I'm using markdown "reference style" links for readability.
*** Reference links are enclosed in brackets [ ] instead of parentheses ( ).
*** See the bottom of this document for the declaration of the reference variables
*** for contributors-url, forks-url, etc. This is an optional, concise syntax you may use.
*** https://www.markdownguide.org/basic-syntax/#referenc
e-style-links
-->

<!-- ABOUT THE PROJECT -->
## About The Project
This simulator was developed as part of my master thesis within Cybernetics and Robotics at Norwegian University of Sceince and Technology (NTNU). The goal of the thesis was to investigate how micro indoor drones could be deployed incrementally into a GNSS denied disaster area to aid the localization of first responders.

<!-- GETTING STARTED -->
## Getting Started

### Prerequisites (with download links)
* [python](https://www.python.org/downloads/)
* [numpy](https://pypi.org/project/numpy/)
* [matplotlib](https://pypi.org/project/matplotlib/)
* [SciencePlots](https://pypi.org/project/SciencePlots/)

### Installation

1. Clone the repo
   ```sh
   git clone https://github.com/erllon/Simulator_MScThesis.git
   ```
2. Install required packages (see above)

<!-- C++ VERSION -->
## C++ version (`cpp/`)
The simulator has been ported to C++17 (Eigen, nlohmann/json, and Matplot++ for plotting). Dependencies are downloaded by CMake if they are not installed. Plotting needs [gnuplot](http://www.gnuplot.info/) at runtime.
```sh
cmake -S cpp -B cpp/build
cmake --build cpp/build --config Release
# run from the repository root so that json_files/ is found
cpp/build/run_1D        # --no-plot, --seed N, --out FILE.json
cpp/build/run_2D        # also --env NAME (e.g. stripa, obs_zig_zag), --delta-expl-angle RAD
cpp/build/repeat_deployment json_files/test_1D.json
```
Configure with `-DSIM_ENABLE_PLOTTING=OFF` to build only the simulation (no Matplot++/gnuplot). The executables write the same .json format as the Python scripts. The animated replay/save of the Python version is not ported.

<!-- USAGE EXAMPLES -->
## Usage
* _run_1D.py_ will simulate the 1D potential field approach
* _run_2D.py_ will simulate the noved incremental deployment scheme proposed for 2D
* Both the above-mentioned files produce a .json file so that the deployment can be replayed. For replaying a previous deployment, run _repeat_deployment.py_
<figure><img src="images/Line_explore_correct_force_6_drones_deployment_smaller_markersize.png"><figcaption>Deployment in 1D</figcaption></figure>

<figure><img src="images/Line_explore_correct_force_6_drones_all_F_and_xi_6.png"><figcaption>Experienced force as the agents deploy and inverse RSS distance for agent 6</figcaption></figure>

<figure><img src="images/deployment_comp_uniform_large_cR_15_drones_3_correct_annotations_wo_labelbox2.png"><figcaption>2D deployment in an empty rectangular environment</figcaption></figure>

<figure><img src="images/deployment_redoing_zig_zag_test_30_drones_54_correct_annotations_wo_labelbox.png"><figcaption>Deployment in an environnment with vertical obstacles</figcaption></figure>

<figure><img src="images/deployment_redoing_stripa_test_80_drones_9_wo_labelbox_zig_zag_figsize.png"><figcaption>Deployment in an environnment with vertical obstacles</figcaption></figure>
