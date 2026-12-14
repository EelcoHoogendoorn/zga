//! Pure-GA 3D PGA scene raytracer compiled identically for CPU and native SPIR-V GPU.

const ray = @import("ray.zig");
const pga = ray.pga;

const Hit = struct {
    hit: bool,
    t: f32,
    body: u32,
    local_point: pga.Point,
    local_surface: pga.Surface,
};

inline fn castRay(u: anytype, ray_origin: pga.Point, ray_dir: pga.Point, skip_body: u32) Hit {
    var best = Hit{
        .hit = false,
        .t = 1e20,
        .body = 0,
        .local_point = pga.origin(),
        .local_surface = pga.Surface.fromArray(.{ 0, 0, 1, 0 }),
    };

    const face_planes = [6]pga.Plane{
        pga.plane(1.0, 0.0, 0.0, -0.5),
        pga.plane(-1.0, 0.0, 0.0, -0.5),
        pga.plane(0.0, 1.0, 0.0, -0.5),
        pga.plane(0.0, -1.0, 0.0, -0.5),
        pga.plane(0.0, 0.0, 1.0, -0.5),
        pga.plane(0.0, 0.0, -1.0, -0.5),
    };
    const face_surfaces = [6]pga.Surface{
        pga.Surface.fromArray(.{ 1.0, 0.0, 0.0, -0.5 }),
        pga.Surface.fromArray(.{ -1.0, 0.0, 0.0, -0.5 }),
        pga.Surface.fromArray(.{ 0.0, 1.0, 0.0, -0.5 }),
        pga.Surface.fromArray(.{ 0.0, -1.0, 0.0, -0.5 }),
        pga.Surface.fromArray(.{ 0.0, 0.0, 1.0, -0.5 }),
        pga.Surface.fromArray(.{ 0.0, 0.0, -1.0, -0.5 }),
    };

    const count = u.body_count;
    var bi: u32 = 0;
    while (bi < count) : (bi += 1) {
        if (bi == skip_body) continue;

        const inv = ray.loadIndexed(pga.PointMap, u, "local_from_world", bi);
        const o_loc = inv.of(ray_origin);
        const d_loc = inv.of(ray_dir);
        const ray_line = o_loc.vee(o_loc.add(d_loc));

        var fi: u32 = 0;
        while (fi < 6) : (fi += 1) {
            const pl = face_planes[fi];
            const denom = pl.vee(d_loc).scalarValue();
            if (@abs(denom) < 1e-6) continue;

            const num = -pl.vee(o_loc).scalarValue();
            const t = num / denom;
            if (t <= 1e-4 or t >= best.t) continue;

            const raw_hit = ray_line.wedge(pl);
            const hit_w = pga.e.w.vee(raw_hit).scalarValue();
            if (@abs(hit_w) < 1e-7) continue;
            const hit_pt = raw_hit.divScalar(hit_w);

            const hx = pga.e.x.vee(hit_pt).scalarValue();
            const hy = pga.e.y.vee(hit_pt).scalarValue();
            const hz = pga.e.z.vee(hit_pt).scalarValue();
            const eps: f32 = 0.5005;
            if (@abs(hx) <= eps and @abs(hy) <= eps and @abs(hz) <= eps) {
                best.hit = true;
                best.t = t;
                best.body = bi;
                best.local_point = hit_pt;
                best.local_surface = face_surfaces[fi];
            }
        }
    }
    return best;
}

inline fn shadeRay(
    u: anytype,
    eye: pga.Point,
    forward: pga.Point,
    right: pga.Point,
    up: pga.Point,
    light_dir: pga.Point,
    ndc_x: f32,
    ndc_y: f32,
) ray.Rgb {
    const fov_scale: f32 = 0.46;
    const ray_raw = forward
        .add(right.scale(ndc_x * fov_scale))
        .add(up.scale(ndc_y * fov_scale));
    const ray_dir = ray_raw.divScalar(ray_raw.antinorm());

    const hit = castRay(u, eye, ray_dir, 999);
    if (!hit.hit) {
        const bg_t = ray.clamp01(0.5 * (ndc_y + 1.0));
        return .{
            .r = 0.06 + 0.05 * bg_t,
            .g = 0.07 + 0.06 * bg_t,
            .b = 0.10 + 0.08 * bg_t,
        };
    }

    const w_from_l = ray.loadIndexed(pga.PointMap, u, "world_from_local", hit.body);
    const world_pt = w_from_l.of(hit.local_point);
    const surf_map = ray.loadIndexed(pga.SurfaceMap, u, "surface_to_world", hit.body);
    const world_surf = surf_map.of(hit.local_surface);

    const n_len = world_surf.norm();
    const unit_surf = world_surf.divScalar(if (n_len > 1e-6) n_len else 1.0);

    const view_dot = unit_surf.vee(ray_dir).scalarValue();
    const orient_surf = if (view_dot > 0.0) unit_surf.neg() else unit_surf;
    const n_dot_l = ray.clamp01(orient_surf.vee(light_dir).scalarValue());

    const up_dir = pga.direction(0.0, 0.0, 1.0);
    const hemi = 0.5 + 0.5 * orient_surf.vee(up_dir).scalarValue();

    const shadow_hit = castRay(u, world_pt, light_dir, hit.body);
    const vis: f32 = if (shadow_hit.hit) 0.28 else 1.0;

    var col = [3]f32{
        u.colors[hit.body][0],
        u.colors[hit.body][1],
        u.colors[hit.body][2],
    };
    if (hit.body == 6) {
        const wx = pga.e.x.vee(world_pt).scalarValue();
        const wy = pga.e.y.vee(world_pt).scalarValue();
        const gx: i32 = @intFromFloat(@floor(wx * 2.0));
        const gy: i32 = @intFromFloat(@floor(wy * 2.0));
        const checker = ((gx + gy) & 1) == 0;
        const boost: f32 = if (checker) 1.25 else 0.80;
        col[0] *= boost;
        col[1] *= boost;
        col[2] *= boost;
    } else {
        const lx = @abs(pga.e.x.vee(hit.local_point).scalarValue());
        const ly = @abs(pga.e.y.vee(hit.local_point).scalarValue());
        const lz = @abs(pga.e.z.vee(hit.local_point).scalarValue());
        const near_edge: u32 = @as(u32, @intFromBool(lx > 0.455)) +
            @as(u32, @intFromBool(ly > 0.455)) +
            @as(u32, @intFromBool(lz > 0.455));
        if (near_edge >= 2) {
            col[0] *= 0.48;
            col[1] *= 0.48;
            col[2] *= 0.48;
        }
    }

    const half_raw = light_dir.sub(ray_dir);
    const half_len = half_raw.antinorm();
    const half_dir = half_raw.divScalar(if (half_len > 1e-6) half_len else 1.0);
    const ndoth = ray.clamp01(orient_surf.vee(half_dir).scalarValue());
    const p2 = ndoth * ndoth;
    const p4 = p2 * p2;
    const spec = vis * 0.25 * (p4 * p4);

    const lit = 0.24 * hemi + vis * 0.82 * n_dot_l;
    return .{
        .r = ray.clamp01(col[0] * lit + spec),
        .g = ray.clamp01(col[1] * lit + spec),
        .b = ray.clamp01(col[2] * lit + spec),
    };
}

pub inline fn tracePixel(u: anytype, px: u32, py: u32) u32 {
    const wf: f32 = @floatFromInt(u.width);
    const hf: f32 = @floatFromInt(u.height);
    const aspect = wf / hf;

    const eye = ray.loadField(pga.Point, u, "eye");
    const forward = ray.loadField(pga.Point, u, "forward");
    const right = ray.loadField(pga.Point, u, "right");
    const up = ray.loadField(pga.Point, u, "up");
    const light_dir = ray.loadField(pga.Point, u, "light_dir");

    const offsets = [4][2]f32{
        .{ 0.25, 0.25 },
        .{ 0.75, 0.25 },
        .{ 0.25, 0.75 },
        .{ 0.75, 0.75 },
    };
    var acc_r: f32 = 0.0;
    var acc_g: f32 = 0.0;
    var acc_b: f32 = 0.0;

    var si: u32 = 0;
    while (si < 4) : (si += 1) {
        const off = offsets[si];
        const ndc_x = ((@as(f32, @floatFromInt(px)) + off[0]) / wf * 2.0 - 1.0) * aspect;
        const ndc_y = 1.0 - (@as(f32, @floatFromInt(py)) + off[1]) / hf * 2.0;
        const c = shadeRay(u, eye, forward, right, up, light_dir, ndc_x, ndc_y);
        acc_r += c.r;
        acc_g += c.g;
        acc_b += c.b;
    }

    return ray.packRgba8(@sqrt(acc_r * 0.25), @sqrt(acc_g * 0.25), @sqrt(acc_b * 0.25));
}
