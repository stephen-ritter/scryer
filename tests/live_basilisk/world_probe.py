#!/usr/bin/env python3
"""Live conformance: drive scryer with a real Basilisk `vizInterface` world.

This is not a stand-in: the C++ `vizInterface` module (noDisplay mode) dials
scryer as a ZMQ REQ world, exactly like the yard's flights. The world is a
free-flying hub with an instrument camera, a kinematic Earth filling the
view, and the sun on the wire; scryer must complete the greeting inside
`InitializeSimulation`, answer every tick, and return PNG frames the
Basilisk camera module decodes to a valid image message — with the planet
actually lit and in the pixels.

Earth and sun are `createCustomGravObject` bodies whose state messages the
probe writes itself between steps: the same `planetBodyInMsg` port that a
SPICE world would attach, without requiring SPICE kernels in the wheel.
Their radii stay off the wire (gravity bodies default to 0), so scryer must
resolve them from its own body dictionary, as it does for every mission
script that names known planets.

Run it via `run_live_probe.sh` (starts scryer, then this world). Any
failure exits non-zero with a message. Requires a Python environment with
Basilisk installed (set `BSK_PYTHON`).
"""

import os
import struct
import sys
import zlib

from Basilisk.architecture import messaging
from Basilisk.simulation import camera, extForceTorque, gravityEffector, spacecraft
from Basilisk.utilities import SimulationBaseClass, macros, simIncludeGravBody, vizSupport

PORT = os.environ.get("SCRYER_PORT", "5556")
SIM_DURATION_S = 6.0
TICK_S = 1.0
RENDER_RATE_S = 2.0

# The camera looks at Earth's disk center with the sun behind it: the
# disk center reads the shipped texture's ocean point (u=0.5, v=0.5, the
# Gulf of Guinea in the pinned earth map) times the Lambert shade 1.05.
EARTH_OCEAN = (30, 59, 117)
SHADE = 1.05


def png_rows(buf: bytes):
    """Decode an 8-bit RGBA PNG into rows of bytearray pixels.

    Minimal by design (struct + zlib): the probe must grade images with no
    dependencies beyond the Basilisk wheel's own stdlib.
    """
    if buf[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("reply is not a png")
    pos, idat, ihdr = 8, b"", None
    while pos + 8 <= len(buf):
        (length,) = struct.unpack(">I", buf[pos:pos + 4])
        kind = buf[pos + 4:pos + 8]
        data = buf[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBB", data[:10])
        elif kind == b"IDAT":
            idat += data
        pos += 12 + length
    width, height, depth, color = ihdr
    if (depth, color) != (8, 6):
        raise ValueError(f"png is {depth}-bit color type {color}, expected rgba8")
    raw = zlib.decompress(idat)
    stride, bpp = width * 4, 4
    rows, prev = [], bytearray(stride)
    i = 0
    for _ in range(height):
        filter_type = raw[i]
        i += 1
        line = bytearray(raw[i:i + stride])
        i += stride
        if filter_type == 1:
            for x in range(bpp, stride):
                line[x] = (line[x] + line[x - bpp]) & 0xFF
        elif filter_type == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 0xFF
        elif filter_type == 3:
            for x in range(stride):
                left = line[x - bpp] if x >= bpp else 0
                line[x] = (line[x] + ((left + prev[x]) >> 1)) & 0xFF
        elif filter_type == 4:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 0xFF
        rows.append(line)
        prev = line
    return rows


def pixel(rows, x, y):
    line = rows[y]
    return tuple(line[x * 4:x * 4 + 4])


def near(actual, want, tol):
    return all(abs(a - w) <= tol for a, w in zip(actual, want))


def grade_pixels(buffers):
    """Earth fills the frame: the disk center is the pinned texture's
    ocean texel (sha256-pinned, so this is an exact prediction) times
    the Lambert shade; any lit surface (ocean, land, cloud) must cover
    the off-axis point."""
    for buf in buffers:
        rows = png_rows(buf)
        center = pixel(rows, 32, 32)
        corner = pixel(rows, 8, 8)
        want_center = tuple(int(round(c * SHADE)) for c in EARTH_OCEAN) + (255,)
        if not near(center, want_center, 6):
            return f"disk center {center}, want {want_center} +/-6 (textured earth lit by wire sun)"
        if sum(corner[:3]) < 60:
            return f"off-axis pixel {corner} is dark, not an earth surface"
    return None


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
    # 120 deg about (1, 1, -1): the opnav boresight (+z_B) points along
    # inertial -x, straight at Earth sitting at the origin (verified
    # against Basilisk's own MRP2C).
    sc.hub.sigma_BNInit = [1.0, 1.0, -1.0]

    ext_ft = extForceTorque.ExtForceTorque()
    ext_ft.ModelTag = "worldprobe_extFT"
    sc.addDynamicEffector(ext_ft)

    sc_sim.AddModelToTask("DYN_TASK", sc)
    sc_sim.AddModelToTask("DYN_TASK", ext_ft)

    # Kinematic Earth and sun: custom gravity bodies (no SPICE), states
    # written by this script. The sun along +x behind the camera lights
    # the face the camera sees.
    gf = simIncludeGravBody.gravBodyFactory()
    earth = gf.createCustomGravObject("Earth", mu=398_600.441_8e9)
    sun = gf.createCustomGravObject("Sun", mu=1.327_124_400_18e20)
    sc.gravField.gravBodies = gravityEffector.GravBodyVector([earth, sun])

    earth_msg = messaging.SpicePlanetStateMsg()
    sun_msg = messaging.SpicePlanetStateMsg()
    earth.planetBodyInMsg.subscribeTo(earth_msg)
    sun.planetBodyInMsg.subscribeTo(sun_msg)

    def write_body(msg, name, pos, t_ns):
        payload = messaging.SpicePlanetStateMsgPayload()
        payload.PlanetName = name
        payload.PositionVector = [float(c) for c in pos]
        payload.VelocityVector = [0.0, 0.0, 0.0]
        payload.J20002Pfix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        payload.J20002Pfix_dot = [[0.0] * 3] * 3
        msg.write(payload, int(t_ns))

    write_body(earth_msg, "Earth", [0.0, 0.0, 0.0], 0)
    write_body(sun_msg, "Sun", [1.496e11, 0.0, 0.0], 0)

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
    for t_s in range(1, int(SIM_DURATION_S) + 1):
        t_ns = macros.sec2nano(t_s)
        write_body(earth_msg, "Earth", [0.0, 0.0, 0.0], t_ns)
        write_body(sun_msg, "Sun", [1.496e11, 0.0, 0.0], t_ns)
        sc_sim.ConfigureStopTime(t_ns)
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

    # Grade the images scryer dumped (--dump-images): the payload's pixel
    # bytes never reach python, but the reply bytes on disk are exactly
    # what the C++ side decoded.
    dump_dir = os.environ.get("SCRYER_DUMP")
    if not dump_dir:
        print("FAIL: SCRYER_DUMP is not set (run via run_live_probe.sh)", file=sys.stderr)
        return 1
    files = sorted(f for f in os.listdir(dump_dir) if f.endswith(".png"))
    if len(files) < 3:
        print(f"FAIL: wanted >=3 dumped images, found {files}", file=sys.stderr)
        return 1
    buffers = []
    for name in files:
        with open(os.path.join(dump_dir, name), "rb") as handle:
            buffers.append(handle.read())
    problem = grade_pixels(buffers)
    if problem:
        print(f"FAIL: rendered pixels: {problem}", file=sys.stderr)
        return 1
    print(
        f"live Basilisk world: PASS ({len(valid_frames)} valid images over "
        f"{SIM_DURATION_S}s at t={valid_frames[0][0]}..{valid_frames[-1][0]} ns, "
        f"earth pixels graded)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
