"""Execute native Zig-compiled SPIR-V compute shaders on the GPU via `wgpu`
(`WGPUShaderSourceSPIRV` -> Naga -> Vulkan/Metal/DX12), verify CPU vs. GPU pixel
parity, and save animations into `media/`.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import wgpu

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "media"

WIDTH = 480
HEIGHT = 360

DEMOS = {
    "splats": ("splats_shader", "splats_frames.bin", "splats_cpu0.rgba", 60, "splats.gif"),
    "portals": ("portals_shader", "portals_frames.bin", "portals_cpu0.rgba", 60, "portals.gif"),
    "physics": ("physics_shader", "physics_frames.bin", "physics_cpu0.rgba", 120, "physics.gif"),
    "scene": ("scene_shader", "scene_frames.bin", "scene_cpu0.rgba", 60, "scene.gif"),
}


def run_demo(device: wgpu.GPUDevice, name: str) -> None:
    shader_stem, frames_name, cpu_name, n_frames, gif_name = DEMOS[name]
    spv_path = ROOT / "zig-out" / "bin" / f"{shader_stem}.naga.spv"
    uniforms_path = ROOT / "zig-out" / "data" / frames_name
    cpu_ref_path = ROOT / "zig-out" / "data" / cpu_name
    out_gif = OUT_DIR / gif_name

    spv_bytes = spv_path.read_bytes()
    uniforms_all = uniforms_path.read_bytes()
    frame_stride = len(uniforms_all) // n_frames
    assert frame_stride * n_frames == len(uniforms_all)

    shader_module = device.create_shader_module(label=f"zga_{name}_spirv", code=spv_bytes)

    pixel_bytes = WIDTH * HEIGHT * 4
    uniform_buf = device.create_buffer(
        size=frame_stride,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
    )
    pixel_buf = device.create_buffer(
        size=pixel_bytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
    )
    readback_buf = device.create_buffer(
        size=pixel_bytes,
        usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
    )

    bgl = device.create_bind_group_layout(
        entries=[
            {
                "binding": 0,
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
            },
            {
                "binding": 1,
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": wgpu.BufferBindingType.storage},
            },
        ]
    )
    pipeline = device.create_compute_pipeline(
        layout=device.create_pipeline_layout(bind_group_layouts=[bgl]),
        compute={"module": shader_module, "entry_point": "main"},
    )
    bind_group = device.create_bind_group(
        layout=bgl,
        entries=[
            {"binding": 0, "resource": {"buffer": uniform_buf, "offset": 0, "size": frame_stride}},
            {"binding": 1, "resource": {"buffer": pixel_buf, "offset": 0, "size": pixel_bytes}},
        ],
    )

    frames: list[Image.Image] = []
    t0 = time.perf_counter()
    gpu_frame0: np.ndarray | None = None

    for fi in range(n_frames):
        chunk = uniforms_all[fi * frame_stride : (fi + 1) * frame_stride]
        device.queue.write_buffer(uniform_buf, 0, chunk)

        encoder = device.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        cpass.set_pipeline(pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups((WIDTH + 7) // 8, (HEIGHT + 7) // 8, 1)
        cpass.end()
        encoder.copy_buffer_to_buffer(pixel_buf, 0, readback_buf, 0, pixel_bytes)
        device.queue.submit([encoder.finish()])

        readback_buf.map_sync(wgpu.MapMode.READ)
        raw = bytes(readback_buf.read_mapped())
        readback_buf.unmap()

        rgba = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4).copy()
        if fi == 0:
            gpu_frame0 = rgba
        frames.append(Image.fromarray(rgba[:, :, :3], mode="RGB"))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cpu_ref = np.frombuffer(cpu_ref_path.read_bytes(), dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)
    assert gpu_frame0 is not None
    diff = np.abs(gpu_frame0.astype(np.int16) - cpu_ref.astype(np.int16))

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    q_frames = [
        im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
        for im in frames
    ]
    q_frames[0].save(
        out_gif,
        save_all=True,
        append_images=q_frames[1:],
        duration=40,
        loop=0,
        optimize=True,
    )
    print(
        f"[{name:7s}] spv={len(spv_bytes):,}B  abi={frame_stride}B  "
        f"{n_frames}f in {elapsed_ms:.1f}ms ({elapsed_ms / n_frames:.2f}ms/f)  "
        f"cpu==gpu={float(np.mean(diff.max(axis=-1) == 0)) * 100:.2f}% "
        f"(mean={float(diff.mean()):.5f})  -> {out_gif.relative_to(ROOT)} ({out_gif.stat().st_size / 1024:.1f} KB)"
    )


def run_unified_gpu_only(device: wgpu.GPUDevice) -> None:
    """Upload `UnifiedState` once at t = 0, then step 120 frames of GPU physics
    (`unified_sim_shader`) and raytrace (`unified_render_shader`) directly in VRAM.
    Verifies frame 120 against 120 frames of CPU Zig physics and rendering.
    """
    n_frames = 120
    sim_spv = (ROOT / "zig-out" / "bin" / "unified_sim_shader.naga.spv").read_bytes()
    ren_spv = (ROOT / "zig-out" / "bin" / "unified_render_shader.naga.spv").read_bytes()
    init_bytes = (ROOT / "zig-out" / "data" / "unified_init.bin").read_bytes()
    cpu_ref120 = np.frombuffer(
        (ROOT / "zig-out" / "data" / "unified_cpu120.rgba").read_bytes(), dtype=np.uint8
    ).reshape(HEIGHT, WIDTH, 4)
    out_gif = OUT_DIR / "unified.gif"

    sim_mod = device.create_shader_module(label="zga_unified_sim", code=sim_spv)
    ren_mod = device.create_shader_module(label="zga_unified_render", code=ren_spv)

    state_size = len(init_bytes)
    pixel_bytes = WIDTH * HEIGHT * 4

    state_buf = device.create_buffer_with_data(
        data=init_bytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
    )
    pixel_buf = device.create_buffer(
        size=pixel_bytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
    )
    readback_buf = device.create_buffer(
        size=pixel_bytes,
        usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
    )

    sim_bgl = device.create_bind_group_layout(
        entries=[
            {
                "binding": 0,
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": wgpu.BufferBindingType.storage},
            }
        ]
    )
    ren_bgl = device.create_bind_group_layout(
        entries=[
            {
                "binding": 0,
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
            },
            {
                "binding": 1,
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": wgpu.BufferBindingType.storage},
            },
        ]
    )

    sim_pipe = device.create_compute_pipeline(
        layout=device.create_pipeline_layout(bind_group_layouts=[sim_bgl]),
        compute={"module": sim_mod, "entry_point": "main"},
    )
    ren_pipe = device.create_compute_pipeline(
        layout=device.create_pipeline_layout(bind_group_layouts=[ren_bgl]),
        compute={"module": ren_mod, "entry_point": "main"},
    )

    sim_bg = device.create_bind_group(
        layout=sim_bgl,
        entries=[{"binding": 0, "resource": {"buffer": state_buf, "offset": 0, "size": state_size}}],
    )
    ren_bg = device.create_bind_group(
        layout=ren_bgl,
        entries=[
            {"binding": 0, "resource": {"buffer": state_buf, "offset": 0, "size": state_size}},
            {"binding": 1, "resource": {"buffer": pixel_buf, "offset": 0, "size": pixel_bytes}},
        ],
    )

    frames: list[Image.Image] = []
    gpu_last: np.ndarray | None = None
    t0 = time.perf_counter()

    for fi in range(n_frames):
        encoder = device.create_command_encoder()
        spass = encoder.begin_compute_pass()
        spass.set_pipeline(sim_pipe)
        spass.set_bind_group(0, sim_bg)
        spass.dispatch_workgroups(1, 1, 1)
        spass.end()

        rpass = encoder.begin_compute_pass()
        rpass.set_pipeline(ren_pipe)
        rpass.set_bind_group(0, ren_bg)
        rpass.dispatch_workgroups((WIDTH + 7) // 8, (HEIGHT + 7) // 8, 1)
        rpass.end()

        encoder.copy_buffer_to_buffer(pixel_buf, 0, readback_buf, 0, pixel_bytes)
        device.queue.submit([encoder.finish()])

        readback_buf.map_sync(wgpu.MapMode.READ)
        raw = bytes(readback_buf.read_mapped())
        readback_buf.unmap()

        rgba = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4).copy()
        if fi == n_frames - 1:
            gpu_last = rgba
        frames.append(Image.fromarray(rgba[:, :, :3], mode="RGB"))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert gpu_last is not None
    diff = np.abs(gpu_last.astype(np.int16) - cpu_ref120.astype(np.int16))

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    q_frames = [
        im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
        for im in frames
    ]
    q_frames[0].save(
        out_gif,
        save_all=True,
        append_images=q_frames[1:],
        duration=40,
        loop=0,
        optimize=True,
    )
    print(
        f"[unified] sim={len(sim_spv):,}B ren={len(ren_spv):,}B  vram={state_size}B  "
        f"{n_frames}f GPU physics+render in {elapsed_ms:.1f}ms ({elapsed_ms / n_frames:.2f}ms/f)  "
        f"after 1200 RK4 steps cpu==gpu={float(np.mean(diff.max(axis=-1) == 0)) * 100:.2f}% "
        f"(mean={float(diff.mean()):.5f})  -> {out_gif.relative_to(ROOT)} ({out_gif.stat().st_size / 1024:.1f} KB)"
    )


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["splats", "unified", "portals", "physics", "scene"]
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    device = adapter.request_device_sync()
    print(f"GPU: {adapter.info['device']} ({adapter.info['backend_type']})")
    for name in targets:
        if name == "unified":
            run_unified_gpu_only(device)
        else:
            run_demo(device, name)


if __name__ == "__main__":
    main()
