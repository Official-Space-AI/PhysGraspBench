"""Episode runner on public Newton 1.8.0.

The arm follows a fixed, scripted path and is not simulated.
The two 2F-140 pads are kinematic bodies posed from the arm path and the jaw width, through the URDF linkage.
Only the object is simulated (VBD), against the pads and the plate.
Why the pads are kinematic is in docs/eval_protocol.md, section 13.

The modules gripper, arm_plan, cards and fields need only numpy and are tested on the CPU.
The modules sim and episode need Newton and Warp, and a CUDA GPU for a whole episode.
"""
