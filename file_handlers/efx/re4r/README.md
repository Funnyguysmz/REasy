# RE4R EFX Stage preview

This branch extends the REasy editor for `.efx.3539837` files. Use a Windows x64 source checkout. Upstream release downloads do not contain this branch.

## Build and launch

Install the normal REasy prerequisites, Visual Studio 2022 C++ tools and a Windows SDK with x64 DXC. The preview uses D3D11 and D3D12. Native GPU pixel programs require shader model 6.6. Run the following from the repository root in an **x64 Native Tools Command Prompt**. Replace the example game path with your local installation folder.

```bat
call prepare_env.bat
.venv\Scripts\python.exe -m pip install Pillow
call tools\build_re4r_efx.cmd
set "RE4R_GAME=C:\Games\RE4"
call run_reasy.bat
```

- Point `RE4R_GAME` at the directory containing `re_chunk_000*.pak`. The quarry also requires the Separate Ways archives under `dlc`. Set `RE4R_STM` to an extracted `natives\stm` directory for loose companion resources. Native materials and levels still need the archives.
- Five helper DLLs are built in `build\re4r`. Set `RE4R_DISABLE_STAGE=1` to use the standard view. REasy also keeps the standard view when Pillow or the optional helpers are missing.
- This preview reads local game resources. It does not require a running game. No game assets or recordings accompany these changes.

## Try the editor

Open an RE4R EFX and select **Stage · RE4R**. The preview controls currently use Chinese labels.

1. Try `0630 · 第一刀` with `wp5003_knife_0000` at frame 21.
2. Select `CHA000 · 原生 MMTR`, enable depth and `原生粒子`, then choose `旧采石场 · st47_101`. Toggle `局部灯` and `探针` to inspect local scene lighting.
3. For a paired example open `chc0_grapple_stealthkill_0000`, select WP5000 and `1101 · 参考动作`, and enable registration. Inspect frames 41–76. The camera is estimated for this shot.
4. The VSDF counter measures tracks that changed the HDR target. A submitted track with no measurable output can fall back to the compatibility renderer. Solo the track to inspect it.

## Validation

Use your own extracted files. This command opens each document in the editor, renders one frame and compares the untouched document with the input bytes. Omit `--quarry` for base-game lighting.

```bat
.venv\Scripts\python.exe tools\check_re4r_efx.py --quarry "path\to\example.efx.3539837"
```

The smoke cases include the two effects above, `chc3_chc0_knife_parry_0000` and `334_00_vanish_0002`. The parry effect references a blade3 socket absent from WP5003. Assign the tip for an approximate attachment.

## Coverage

- The adapter shares REasy's editor, timeline and transport. Supported sprites and strips use RE4 primitive programs with premultiplied or additive blending. Lit draws use `PreCalculateLighting`. Some lighting buffers, temporal feedback and other blend permutations remain incomplete.
- GPU billboards and follow ribbons run RE4 pixel shaders with preview simulation and vertex expansion. GPU meshes retain the D3D11 preview. Measuring each draw adds GPU overhead.
- The quarry loads static geometry, composite props, six spotlights and two local cube maps. Terrain layers, reflections, shadows, exposure and post-processing are approximate. The collision plane and test wall remain separate from the room geometry.
- This is a source preview. Packaged distribution and coverage beyond the tested effects and location remain unverified.
