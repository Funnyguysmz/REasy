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

## Scene and shader controls

Choose **场景与着色器** in the Stage toolbar. The controls are local to the document preview and stay out of the EFX and game archives.

- **关卡** follows the lighting preset by default. Use the selector for a specific SCN, sky only, or another static room ID matching `stNN_NNN`. Set position and yaw, then apply. The optional collision surface uses nearby visible triangles for CPU particles and blade tests. The GPU simulation retains its own collision limits.
- **原生材质** lists material slots, the MMTR path and scalar or vector MDF parameters for the loaded actor, weapon and supported GPU debris. Change the values and reset individual overrides or all overrides.
- **屏幕 HLSL** accepts the body of `float3 effect(float3 rgb, float2 uv, float depth, float actor)`. For example, try `return 1.0 - rgb;`. Compile to preview or explicitly load a trusted local UTF-8 file and watch for edits. Failed compilations keep the last working shader. The input is display RGB after the EFX passes. Depth uses metres. The visible opaque mask includes the actor, weapon and native mesh particles. Use native MMTR, depth and a level preset for both inputs. See [the shader template](screen.hlsl) for the available constants and textures.
- **镜头** offers 2×2 supersampling for native viewports below 1.4 MP. Enable the screen pass for edge smoothing, exposure, screen-space occlusion, depth of field and motion blur. Blur estimates motion from consecutive rendered frames.
- **绘制诊断** reports per-frame VSDF coverage, GPU mesh submissions, fallback reasons and the MMTR jobs built for this model. A submitted mesh can still be fully occluded.

For the GPU mesh sample open `334_00_vanish_0001`, choose motion 1101, enable **从 F0 起播放特效** on the first page and apply. Go to frame 82 and solo tracks 0 and 5 separately. The original motion window otherwise excludes the delayed spawn.

## Validation

Use your own extracted files. This command opens each document, renders through Stage and checks untouched EFX bytes. The optional `--studio` exercises the material catalog, room, mask, HLSL compilation and failure recovery. Omit `--quarry` to use a base-game room.

```bat
.venv\Scripts\python.exe tools\check_re4r_efx.py --studio --quarry "path\to\example.efx.3539837"
```

Other smoke cases include `chc3_chc0_knife_parry_0000` and `334_00_vanish_0002`. The parry effect references a blade3 socket absent from WP5003. Assign the tip for an approximate attachment.

## Coverage

- The adapter shares REasy's editor, timeline and transport. Supported sprites and strips use RE4 primitive programs with premultiplied or additive blending. Lit draws use `PreCalculateLighting`. Some lighting buffers, temporal feedback and blend permutations remain incomplete.
- GPU billboards and follow ribbons run RE4 pixel shaders with preview simulation and vertex expansion. Supported opaque, single-material GPU meshes run the RE4 DeferredStatic MMTR in the same D3D12 G-buffer as the actor. Expansion is limited to 1.5 million vertices per layer. Other mesh types retain the D3D11 preview.
- Tested SCNs are `st40_200` with two lighting presets, `st43_300` and `st47_101`. Other IDs depend on the same path and component conventions and may need manual positioning. Static meshes and composite props use preview shading, a 255-tile material atlas, 16 ground layers, alpha cutouts, up to 32 local lights and 32 BC6H probes. The loader reports plain surfaces and texture overflow.
- Static rooms omit gameplay streaming, quests and dynamic objects. Lighting, material layering, shadows, reflections and post effects are approximations. The screen pass is an editor extension. It does not install a shader in RE4. Shader variants outside the tested cases, packaged builds and full game parity remain unverified.
