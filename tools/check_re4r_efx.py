"""Exercise the RE4 editor and native forward pass using caller-provided files."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--quarry", action="store_true", help="Requires Separate Ways assets")
    parser.add_argument("--studio", action="store_true", help="Exercise the Stage shader, mask and SCN controls")
    args = parser.parse_args()
    from file_handlers.efx.re4r import available
    if not available():
        parser.error("Install Pillow and run tools/build_re4r_efx.cmd first.")
    from file_handlers.efx.efx_handler import EfxHandler
    from file_handlers.efx.re4r.editor import setup

    app = setup()
    for path in args.files:
        raw = path.read_bytes()
        handler = EfxHandler()
        handler.filepath = str(path.resolve())
        handler.read(raw)
        assert handler.document.effect.version == 3539837
        editor = handler.create_viewer()
        panel = editor.re4_panel
        pair = "grapple_stealthkill_0000" in path.name
        debris = "334_00_vanish_0001" in path.name
        panel.free_efx = debris
        panel.skin.setCurrentIndex(2)
        if pair:
            panel.weapon.setCurrentIndex(1)
        panel.clip.setCurrentIndex(4 if pair or debris else 1)
        if pair:
            panel.reg.setChecked(True)
        panel.native_particles.setChecked(True)
        panel.level.setCurrentIndex(4 if args.quarry else 1)
        panel.debounce.stop()
        panel.refresh()
        scene = panel.cv.scene
        assert scene and scene.native_mat and scene.native_fx
        tick = 82 if debris else 65 if pair else 17 if scene.gpu_layers else 21
        image = scene.image(min(tick, scene.last), 720, 406)
        assert not image.isNull() and not scene.fx_errors and not scene.sim.fx_failures
        if args.quarry:
            stats = scene.level_info
            assert (stats["instances"], stats["spots"], stats["probes"]) == (747, 6, 2)
        if pair or "wp5003_knife_0000" in path.name:
            assert scene.fx_drawn
        if "knife_parry_0000" in path.name or "334_00_vanish_0002" in path.name:
            assert scene.fx_drawn.intersection(scene.gpu_layers)
        if debris:
            assert scene.mesh_submitted == {0, 5}
        if args.studio:
            panel.open_studio()
            studio = panel.studio
            stats = scene.level_info
            assert stats["terrain"] == 16 and stats["cutouts"] and not stats["overflow"]
            studio.tabs.setCurrentIndex(1)
            assert studio.slot.count() and studio.param.count()
            studio.tabs.setCurrentIndex(2)
            studio.preset(3)
            mask = scene.image(tick, 720, 406)
            assert not panel.screen.issue and scene.actor_mask.any() and not scene.actor_mask.all()
            assert image != mask
            studio.body.setPlainText("return 1.0-rgb;")
            studio.compile()
            inverse = scene.image(tick, 720, 406)
            assert not panel.screen.issue and inverse != image and inverse != mask
            studio.body.setPlainText("broken shader")
            studio.compile()
            assert panel.screen.body == "return 1.0-rgb;" and "保留" in studio.status.text()
            studio.tabs.setCurrentIndex(4)
            assert "gbuffer" in studio.diagnostics.toPlainText()
            studio.close()
            print(stats["room"], stats["instances"], "instances", stats["terrain"], "terrain layers")
        assert handler.document.write() == raw
        print(path.name, "native", sorted(scene.fx_drawn), "mesh", sorted(scene.mesh_submitted), "fallback", sorted(scene.fx_fallback))
        editor.close()
        editor.deleteLater()
        app.processEvents()
    print("PASS")


if __name__ == "__main__":
    main()
