
# mujoco-ros2-sil

This sets up a SiL testbed (currently only has a simple AEB controller). The MuJoCo simulation acts as a plant to publish data over ROS 2 Jazzy. Runs are visualized live in Foxglove and recorded with rosbag2 (MCAP) for replay. Environment is managed with Pixi/RoboStack. Currently a work in progress...

## Setup
```
brew install pixi
pixi install
pixi shell
```
## Run MuJoCo
```
T1 $ pixi run sim
T1 $ pixi run plot
```
## Run Foxglove
```
Foxglove → Manage layouts → Import from file → foxglove/sil_layout.json (connection address ws://localhost:8765)

T1 $ pixi run node
T2 $ pixi run bridge
```
## Demo
![aeb rosbag in foxglove](foxglove/demo.gif)