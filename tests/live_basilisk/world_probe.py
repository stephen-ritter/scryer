#!/usr/bin/env python3
"""Live conformance: drive scryer with a real Basilisk `vizInterface` world.

This is not a stand-in: the C++ `vizInterface` module (noDisplay mode) dials
scryer as a ZMQ REQ world, exactly like the yard's flights. The world is a
free-flying hub plus one instrument camera; scryer must complete the
greeting inside `InitializeSimulation`, answer every tick, and return PNG
frames the Basilisk camera module decodes to a valid image message.

Run it via `run_live_probe.sh` (starts scryer, then this world). Any
failure exits non-zero with a message. Requires a Python environment with
Basilisk installed (set `BSK_PYTHON`).
"""

import os
import sys

from Basilisk.architecture import messaging
from Basilisk.simulation import camera, extForceTorque, spacecraft
from Basilisk.utilities import SimulationBaseClass, macros, vizSupport

PORT = os.environ.get("SCRYER_PORT", "5556")
SIM_DURATION_S = 6.0
TICK_S = 1.0
RENDER_RATE_S = 2.0


def main() -> int:
    sc_sim = SimulationBaseClass.SimBaseClass()
    # Basilisk's SimBaseClass requires an explicit process owning the task
    # (the yard's harness law; a bare CreateNewTask segfaults the wheel).
    process = sc_sim.CreateNewProcess("worldProcess", priority=3)
    process.addTask(sc_sim.CreateNewTask("DYN_TASK", macros.sec2nano(TICK_S)))

    sc = spacecraft.Spacecraft()
    sc.ModelTag = "worldprobe"
    sc.hub.mHub = 500.0  # [kg]
    # In-orbit initial state: a craft at the central body's origin is the
    # known scene-generator degeneracy, so start moving at 7000 km.
    sc.hub.r_CN_NInit = [[7_000_000.0], [0.0], [0.0]]  # [m]
    sc.hub.v_CN_NInit = [[0.0], [7_500.0], [0.0]]  # [m/s]

    ext_ft = extForceTorque.ExtForceTorque()
    ext_ft.ModelTag = "worldprobe_extFT"
    sc.addDynamicEffector(ext_ft)

    sc_sim.AddModelToTask("DYN_TASK", sc)
    sc_sim.AddModelToTask("DYN_TASK", ext_ft)

    # Real vizInterface, headless two-way mode: the C++ module dials scryer
    # and blocks in InitializeSimulation until the greeting lands.
    vizSupport.enableUnityVisualization(
        sc_sim, "DYN_TASK", [sc], saveFile=None, noDisplay=True
    )
    viz = sc_sim.vizMessenger
    viz.reqPortNumber = str(PORT)

    # One instrument camera on a render cadence: on each render tick the C++
    # side asks scryer for an image and decodes the reply.
    cam_mod = camera.Camera()
    cam_mod.ModelTag = "worldprobe-eye"
    cam_mod.cameraID = 1
    cam_mod.cameraIsOn = 1
    cam_mod.resolution = [64, 64]  # [px]
    cam_mod.fieldOfView = 0.5  # [rad]
    cam_mod.renderRate = int(macros.sec2nano(RENDER_RATE_S))  # [ns]
    cam_mod.parentName = sc.ModelTag

    # Registration order is load-bearing: addCamMsgToModule allocates the
    # opnavImageOutMsgs slot the image input subscribes to.
    viz.addCamMsgToModule(cam_mod.cameraConfigOutMsg)
    cam_mod.imageInMsg.subscribeTo(viz.opnavImageOutMsgs[0])
    sc_sim.AddModelToTask("DYN_TASK", cam_mod)

    image_recorder = cam_mod.imageOutMsg.recorder()
    sc_sim.AddModelToTask("DYN_TASK", image_recorder)

    sc_sim.InitializeSimulation()
    sc_sim.ConfigureStopTime(macros.sec2nano(SIM_DURATION_S))
    sc_sim.ExecuteSimulation()

    # Grade: images that arrived must be valid, decoded, non-empty frames.
    # The recorder's first sample (t=0) is the module's reset-time zero msg,
    # invalid by construction; only actual image traffic is graded.
    times = image_recorder.timeTag
    valids = image_recorder.valid
    lengths = image_recorder.imageBufferLength
    arrived = [
        (t, v, n)
        for t, v, n in zip(times, valids, lengths)
        if not (t == 0 and v == 0 and n == 0)
    ]
    valid_frames = [(t, n) for t, v, n in arrived if v == 1 and n > 0]
    if len(valid_frames) < 3:
        print(f"FAIL: wanted >=3 valid images, arrived {len(arrived)}, valid {valid_frames}",
              file=sys.stderr)
        return 1
    for t, v, n in arrived:
        # A sample is either a clean invalid (no image known yet) or a clean
        # valid frame with bytes; half-states mean the wire or decode broke.
        if (v == 0 and n != 0) or (v == 1 and n <= 0):
            print(f"FAIL: inconsistent image at t={t} valid={v} len={n}", file=sys.stderr)
            return 1
    print(
        f"live Basilisk world: PASS ({len(valid_frames)} valid images over "
        f"{SIM_DURATION_S}s at t={valid_frames[0][0]}..{valid_frames[-1][0]} ns)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
