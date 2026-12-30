use viz_wire::pb;

use super::*;

const CARRIER: &str = "chaser";

/// A scene of cubes, each two metres on a side unless a scale says otherwise.
fn scene(names: &[&str], models: Vec<pb::viz_message::CustomModel>) -> SceneStore {
    let mut store = SceneStore::new();
    store.apply(&pb::VizMessage {
        spacecraft: names
            .iter()
            .map(|name| pb::viz_message::Spacecraft {
                spacecraft_name: (*name).into(),
                // Far from every pose a test gives.
                position: vec![1.0e9, 0.0, 0.0],
                rotation: vec![0.0; 3],
                ..Default::default()
            })
            .collect(),
        settings: Some(pb::viz_message::VizSettingsPb {
            custom_models: models,
            ..Default::default()
        }),
        ..Default::default()
    });
    store
}

fn cube(name: &str, size: [f64; 3], color: [i32; 4]) -> pb::viz_message::CustomModel {
    pb::viz_message::CustomModel {
        model_path: "CUBE".into(),
        sim_bodies_to_modify: vec![name.into()],
        scale: size.to_vec(),
        color: color.to_vec(),
        ..Default::default()
    }
}

fn pose(name: &str, position: [f64; 3], sigma: [f64; 3]) -> CraftPose {
    CraftPose { name: name.into(), position: position.to_vec(), sigma: sigma.to_vec() }
}

fn request(poses: Vec<CraftPose>, origin: [f64; 3], directions: &[[f64; 3]]) -> ScanRequest {
    ScanRequest {
        carrier: CARRIER.into(),
        slices: vec![ScanSlice { poses, origin: origin.to_vec(), directions: directions.concat() }],
        max_range_m: 1000.0,
    }
}

const WHITE: [i32; 4] = [255, 255, 255, 255];
const UNIT: [f64; 3] = [1.0, 1.0, 1.0];
/// Metres from the planet's centre, where a coordinate's last digit is a nanometre.
const ORBIT: f64 = 7.0e6;

fn cast_one(store: &SceneStore, poses: Vec<CraftPose>, origin: [f64; 3]) -> ScanReply {
    let reply = Scanner::new().answer(
        &Catalog::default(),
        store,
        &request(poses, origin, &[[1.0, 0.0, 0.0]]),
    );
    assert_eq!(reply.error, "");
    reply
}

#[test]
fn a_ray_measures_to_the_face_of_a_craft_where_the_request_puts_it() {
    let store = scene(&[CARRIER, "station"], vec![cube("station", [2.0, 4.0, 4.0], WHITE)]);
    let poses = vec![
        pose(CARRIER, [ORBIT, 0.0, 0.0], [0.0; 3]),
        pose("station", [ORBIT + 50.0, 0.0, 0.0], [0.0; 3]),
    ];
    let reply = cast_one(&store, poses, [ORBIT + 5.0, 0.0, 0.0]);
    // The cube reaches one metre short of its centre.
    assert!((reply.range_m[0] - 44.0).abs() < 1e-6, "{reply:?}");
    assert_eq!((reply.names[reply.craft[0] as usize].as_str()), "station");
    assert!((reply.incidence[0] - 1.0).abs() < 1e-6 && (reply.reflectance[0] - 1.0).abs() < 1e-3);
}

#[test]
fn a_turned_face_is_farther_and_met_at_its_angle() {
    let store = scene(&[CARRIER, "station"], vec![cube("station", [2.0, 40.0, 40.0], WHITE)]);
    // 30 degrees about z.
    let sigma = [0.0, 0.0, (std::f64::consts::PI / 24.0).tan()];
    let poses = vec![pose(CARRIER, [0.0; 3], [0.0; 3]), pose("station", [50.0, 0.0, 0.0], sigma)];
    let reply = cast_one(&store, poses, [0.0; 3]);
    let slant = 1.0 / 30_f64.to_radians().cos();
    assert!((reply.range_m[0] - (50.0 - slant)).abs() < 1e-6, "{reply:?}");
    assert!((f64::from(reply.incidence[0]) - 30_f64.to_radians().cos()).abs() < 1e-6);
}

#[test]
fn the_nearer_of_two_craft_hides_the_other() {
    let models = vec![cube("station", UNIT, WHITE), cube("tug", UNIT, [0, 0, 0, 255])];
    let store = scene(&[CARRIER, "station", "tug"], models);
    let poses = |tug_y: f64| {
        vec![
            pose(CARRIER, [0.0; 3], [0.0; 3]),
            pose("station", [80.0, 0.0, 0.0], [0.0; 3]),
            pose("tug", [30.0, tug_y, 0.0], [0.0; 3]),
        ]
    };
    let hidden = cast_one(&store, poses(0.0), [0.0; 3]);
    assert_eq!(hidden.names[hidden.craft[0] as usize], "tug");
    assert!(hidden.range_m[0] < 31.0 && hidden.reflectance[0] < 0.01, "{hidden:?}");
    let aside = cast_one(&store, poses(5.0), [0.0; 3]);
    assert_eq!(aside.names[aside.craft[0] as usize], "station");
}

#[test]
fn the_carrier_blocks_only_from_outside_its_bounding_sphere() {
    let models = vec![cube(CARRIER, [2.0; 3], WHITE), cube("station", UNIT, WHITE)];
    let store = scene(&[CARRIER, "station"], models);
    let poses =
        || vec![pose(CARRIER, [0.0; 3], [0.0; 3]), pose("station", [50.0, 0.0, 0.0], [0.0; 3])];
    let within = cast_one(&store, poses(), [0.0; 3]);
    assert_eq!(within.names[within.craft[0] as usize], "station");
    let behind = cast_one(&store, poses(), [-3.0, 0.0, 0.0]);
    assert_eq!(behind.names[behind.craft[0] as usize], CARRIER);
    // The target counts however near it is, as a docking sensor needs.
    let close = cast_one(&store, poses(), [49.4, 0.0, 0.0]);
    assert_eq!(close.names[close.craft[0] as usize], "station");
    assert!((close.range_m[0] - 0.1).abs() < 1e-6, "{close:?}");
}

#[test]
fn a_miss_and_a_return_past_the_range_are_zero() {
    let store = scene(&[CARRIER, "station"], vec![cube("station", UNIT, WHITE)]);
    let place = |x: f64, y: f64| {
        vec![pose(CARRIER, [0.0; 3], [0.0; 3]), pose("station", [x, y, 0.0], [0.0; 3])]
    };
    for poses in [place(50.0, 9.0), place(2000.0, 0.0)] {
        let reply = cast_one(&store, poses, [0.0; 3]);
        assert_eq!((reply.range_m[0], reply.craft[0]), (0.0, -1));
    }
}

#[test]
fn a_scan_that_leaves_a_craft_unplaced_is_refused() {
    let store = scene(&[CARRIER, "station"], vec![]);
    let only = request(vec![pose(CARRIER, [0.0; 3], [0.0; 3])], [0.0; 3], &[]);
    let mut scanner = Scanner::new();
    let catalog = Catalog::default();
    assert_eq!(scanner.scan(&catalog, &store, &only), Err(ScanError::Unplaced("station".into())));
    assert_eq!(scanner.scan(&catalog, &SceneStore::new(), &only), Err(ScanError::NoScene));
    let ghost = request(vec![pose("ghost", [0.0; 3], [0.0; 3])], [0.0; 3], &[]);
    assert_eq!(scanner.scan(&catalog, &store, &ghost), Err(ScanError::Unknown("ghost".into())));
    let bad = request(vec![pose(CARRIER, [f64::NAN; 3], [0.0; 3])], [0.0; 3], &[]);
    assert!(matches!(scanner.scan(&catalog, &store, &bad), Err(ScanError::BadVector(_))));
}

#[test]
fn many_rays_return_in_order_whatever_threads_cast_them() {
    let store = scene(&[CARRIER, "station"], vec![cube("station", [2.0, 14.0, 14.0], WHITE)]);
    let poses =
        || vec![pose(CARRIER, [0.0; 3], [0.0; 3]), pose("station", [50.0, 0.0, 0.0], [0.0; 3])];
    let directions: Vec<[f64; 3]> = (0..20_000)
        .map(|k| {
            let angle = f64::from(k).mul_add(2.0e-5, -0.2);
            [angle.cos(), angle.sin(), 0.0]
        })
        .collect();
    let catalog = Catalog::default();
    let all = Scanner::new().answer(&catalog, &store, &request(poses(), [0.0; 3], &directions));
    let met = all.range_m.iter().filter(|&&r| r > 0.0).count();
    assert!((10_000..20_000).contains(&met), "{met} of 20000 rays meet the wall");
    for k in (0..directions.len()).step_by(997) {
        let one =
            Scanner::new().answer(&catalog, &store, &request(poses(), [0.0; 3], &[directions[k]]));
        assert_eq!(one.range_m[0].to_bits(), all.range_m[k].to_bits(), "ray {k}");
    }
}

#[test]
fn a_painted_wall_reflects_by_the_image_where_the_ray_meets_it() {
    let dir = std::env::temp_dir().join(format!("scene-scan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    // A wall at x = -1 facing -x, its image's top row white and its bottom row black.
    let obj = "mtllib wall.mtl\nv -1 -1 -1\nv -1 1 -1\nv -1 1 1\nv -1 -1 1\n\
               vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn -1 0 0\nusemtl paint\n\
               f 1/1/1 4/4/1 3/3/1\nf 1/1/1 3/3/1 2/2/1\n";
    std::fs::write(dir.join("wall.obj"), obj).expect("obj");
    std::fs::write(dir.join("wall.mtl"), "newmtl paint\nKd 1 1 1\nmap_Kd wall.png\n").expect("mtl");
    image::RgbaImage::from_fn(2, 2, |_, row| {
        image::Rgba(if row == 0 { [255; 4] } else { [0, 0, 0, 255] })
    })
    .save(dir.join("wall.png"))
    .expect("png");

    let model = pb::viz_message::CustomModel {
        model_path: dir.join("wall.obj").to_string_lossy().into_owned(),
        sim_bodies_to_modify: vec!["station".into()],
        scale: vec![1.0; 3],
        ..Default::default()
    };
    let store = scene(&[CARRIER, "station"], vec![model]);
    let at = |z: f64| {
        let poses =
            vec![pose(CARRIER, [0.0; 3], [0.0; 3]), pose("station", [50.0, 0.0, 0.0], [0.0; 3])];
        let reply = cast_one(&store, poses, [0.0, 0.0, z]);
        assert!((reply.range_m[0] - 49.0).abs() < 1e-6, "{reply:?}");
        reply.reflectance[0]
    };
    let (upper, lower) = (at(0.5), at(-0.5));
    std::fs::remove_dir_all(&dir).expect("temp dir goes");
    assert!(upper > 0.99 && lower < 0.01, "upper {upper}, lower {lower}");
}
