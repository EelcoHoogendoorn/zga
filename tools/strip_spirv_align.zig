//! Strip optional SPIR-V `Aligned` memory-access operands from `OpLoad`, `OpStore`, and
//! `OpCopyMemory` instructions so Naga's WebGPU SPIR-V front end accepts Zig-emitted binaries.
//!
//! Usage: strip_spirv_align <input.spv> <output.spv>

const std = @import("std");

const SPIRV_MAGIC: u32 = 0x07230203;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_COPY_MEMORY: u16 = 63;
const MEM_ACCESS_ALIGNED: u32 = 0x0002;

fn stripMemoryAccess(out: *std.ArrayList(u32), alloc: std.mem.Allocator, inst: []const u32, mem_idx: usize) !void {
    const wc = inst.len;
    if (wc <= mem_idx) {
        try out.appendSlice(alloc, inst);
        return;
    }
    const mask = inst[mem_idx];
    if ((mask & MEM_ACCESS_ALIGNED) == 0) {
        try out.appendSlice(alloc, inst);
        return;
    }
    const new_mask = mask & ~MEM_ACCESS_ALIGNED;
    // `Aligned` is the first MemoryAccess bit with an extra operand word, so its literal sits at `mem_idx + 1`.
    const drop_mask_too = (new_mask == 0 and wc == mem_idx + 2);
    const new_wc: u32 = @intCast(if (drop_mask_too) wc - 2 else wc - 1);
    const op: u32 = inst[0] & 0xFFFF;
    try out.append(alloc, (new_wc << 16) | op);
    try out.appendSlice(alloc, inst[1..mem_idx]);
    if (!drop_mask_too) {
        try out.append(alloc, new_mask);
        if (mem_idx + 2 < wc) {
            try out.appendSlice(alloc, inst[mem_idx + 2 .. wc]);
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.gpa;
    const args = try init.minimal.args.toSlice(alloc);
    defer alloc.free(args);

    if (args.len != 3) {
        std.debug.print("usage: {s} <input.spv> <output.spv>\n", .{args[0]});
        return error.InvalidArgs;
    }

    const cwd = std.Io.Dir.cwd();
    const raw = try cwd.readFileAlloc(io, args[1], alloc, .limited(64 * 1024 * 1024));
    defer alloc.free(raw);

    if (raw.len < 20 or (raw.len % 4) != 0) return error.InvalidSpirv;
    const n_words = raw.len / 4;
    const words = try alloc.alloc(u32, n_words);
    defer alloc.free(words);
    for (0..n_words) |i| {
        words[i] = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    }
    if (words[0] != SPIRV_MAGIC) return error.InvalidSpirvMagic;

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(alloc);
    try out.ensureTotalCapacity(alloc, n_words);

    // Copy 5-word SPIR-V header verbatim.
    try out.appendSlice(alloc, words[0..5]);

    var i: usize = 5;
    while (i < n_words) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @intCast(header & 0xFFFF);
        if (wc == 0 or i + wc > n_words) return error.TruncatedSpirv;
        const inst = words[i .. i + wc];
        switch (op) {
            OP_LOAD => try stripMemoryAccess(&out, alloc, inst, 4),
            OP_STORE => try stripMemoryAccess(&out, alloc, inst, 3),
            OP_COPY_MEMORY => try stripMemoryAccess(&out, alloc, inst, 3),
            else => try out.appendSlice(alloc, inst),
        }
        i += wc;
    }

    const out_bytes = try alloc.alloc(u8, out.items.len * 4);
    defer alloc.free(out_bytes);
    for (out.items, 0..) |w, idx| {
        std.mem.writeInt(u32, out_bytes[idx * 4 ..][0..4], w, .little);
    }

    var file = try cwd.createFile(io, args[2], .{});
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var writer = file.writer(io, &buf);
    try writer.interface.writeAll(out_bytes);
    try writer.interface.flush();
}
