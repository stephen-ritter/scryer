# Derived inputs

scryer takes three things from outside this repository.

| Input | Taken from | Licence | Notice |
| --- | --- | --- | --- |
| `crates/viz-wire/proto/vizMessage.proto` | Basilisk's `src/utilities/vizProtobuffer/`, bytes unchanged so both decoders agree | ISC, AVSLab | `crates/viz-wire/proto/NOTICE.md` |
| `crates/scene-core/src/bodies.rs` | radii, flattening, mesh keys and atmosphere parameters mirrored from Basilisk's `astroConstants.h`, through Vizard's `celestialBodyDictionary` | ISC, AVSLab | this file, and that module's header |
| `assets/*.jpg` | ten unmodified equirectangular maps from Solar System Scope | CC BY 4.0 | `LICENSES/ASSETS.md`, `assets/MANIFEST` |

Everything else is written here — including the shaders, every procedural
mesh, and the lighting and haze constants in `crates/renderer-vk`, which are
numbers measured from rendered frames against Basilisk's shipped renderer in
2026. That comparison harness is not part of this repository: it existed to
produce those measurements and needed a licensed binary and an X server to do
it, and each check now stands on its own number and its own control.
