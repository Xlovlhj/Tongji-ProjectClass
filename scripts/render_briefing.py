"""Render the briefing stills by observing a fresh blue-bottle Go1 delivery."""
from types import SimpleNamespace
from run_pick_place import ROOT, save_rgb, use_project_environment


SEED = 101
OUTPUT = ROOT / "output" / "presentation" / "20261216" / "renders"


def delivery():
    """Keep the production sensors and controller untouched during the trial."""
    from hospital import layout
    from run_handoff import make_model, run_trial
    from run_delivery import navigate
    from delivery_display import DeliveryDisplay

    args = SimpleNamespace(seed=SEED, scenario="normal", target="blue", bed="BED_02",
                           view=False, video=False)
    result = dict(navigation="slam", released=False, failure=None, departed=False,
                  timeline=[], **vars(args))
    objects = layout(SEED)
    model = make_model(SEED, args.scenario, result, objects)
    states = {}

    def snapshot(action, data):
        if action not in states:
            states[action] = data.qpos.copy()

    trial = OUTPUT / "capture"
    trial.mkdir(exist_ok=True)

    def depart(model, data, show, inbox):
        if not result["passed"]:
            raise RuntimeError("Handoff failed")
        navigate(model, data, show, inbox[0], objects, trial, result)
        if not result["navigation_ok"]:
            raise RuntimeError("Delivery failed")
        snapshot("bed", data)

    run_trial(args, trial, result, model=model, on_sample=snapshot,
              on_handoff=depart, display_class=DeliveryDisplay)
    return model, states


def photo(model, renderer, pose, target, azimuth, elevation, distance, fovy):
    """Free camera for presentation only, separate from all sensor inputs."""
    import mujoco as mj
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = target
    camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
    model.vis.global_.fovy = fovy
    data = mj.MjData(model)
    data.qpos[:] = pose
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    return renderer.render()


def setup_lighting(model):
    model.vis.headlight.ambient[:] = [.39, .40, .42]
    model.vis.headlight.diffuse[:] = [.43, .43, .42]
    model.vis.headlight.specular[:] = [.12, .12, .12]
    model.light_pos[0] = [-.26, -.36, 1.95]
    model.light_dir[0] = [.296, .22, -.93]
    model.light_cutoff[0] = 65
    model.light_castshadow[0] = True
    model.light_diffuse[0] = [.53, .50, .45]
    model.light_diffuse[1] = [.19, .19, .19]
    model.light_specular[0] = [.16, .15, .14]


def main():
    use_project_environment()
    import mujoco as mj
    if not OUTPUT.resolve().is_relative_to(ROOT):
        raise ValueError(OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if OUTPUT.stat().st_dev != ROOT.stat().st_dev:
        raise ValueError(OUTPUT)
    model, states = delivery()
    setup_lighting(model)
    model.vis.global_.offheight = 1200
    model.vis.global_.offwidth = 1600
    with mj.Renderer(model, height=1200, width=1600) as renderer:
        for stem, state, target, azimuth, elevation, distance, fovy in VIEWS:
            frame = photo(model, renderer, states[state], target,
                          azimuth, elevation, distance, fovy)
            save_rgb(OUTPUT / f"{stem}.png", frame)


VIEWS = [
    ("pharmacy", "hold_position", (.14, .15, .38), 119, -24, 1.97, 40),
    ("release", "release", (.25, .12, .380), 119, -25, 1.97, 40),
    ("go1", "check_handoff", (.54, .02, .218), 134, -24, 1.13, 36),
    ("hospital", "hold_position", (6., .0, .7), 90, -86, 40, 18.8),
    ("grip", "verify_lift", (.215, .494, .433), 121, -16, .423, 39),
    ("wrist", "wrist_measurement", (.535, .02, .60), 124, -21, .69, 42),
    ("bed", "bed", (12.27, -2.12, .46), 51, -20, 2.67, 48),
    ("seat", "bed", (11.47, -2.24, .26), 125, -24, 1.18, 36),
]

if __name__ == "__main__":
    main()
