// Created in 2026 by halthinks (ashen-engineX 0.3.0):
// Native macOS Apple Silicon Metal.framework C-ABI offscreen GPU rasterization bridge.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>
#import <VideoToolbox/VideoToolbox.h>
#import <AVFoundation/AVFoundation.h>
#include <unistd.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

static void write_err(char* buf, size_t cap, NSString* msg) {
    if (!buf || cap == 0) return;
    const char* utf8 = msg ? [msg UTF8String] : "unknown Metal error";
    if (!utf8) utf8 = "unknown Metal error";
    strncpy(buf, utf8, cap - 1);
    buf[cap - 1] = '\0';
}

static NSString* const kMsaaResolveShaderSrc =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct ResolveVSOut { float4 pos [[position]]; };\n"
     "vertex ResolveVSOut msaa_resolve_vs(uint vid [[vertex_id]]) {\n"
     "    ResolveVSOut out;\n"
     "    float2 p = float2(float((vid << 1) & 2), float(vid & 2)) * 2.0 - 1.0;\n"
     "    out.pos = float4(p.x, -p.y, 0.0, 1.0);\n"
     "    return out;\n"
     "}\n"
     "fragment float4 msaa_resolve_fs(ResolveVSOut in [[stage_in]], texture2d_ms<float> ms_tex [[texture(0)]]) {\n"
     "    uint2 gid = uint2(in.pos.xy);\n"
     "    uint ns = ms_tex.get_num_samples();\n"
     "    float4 acc = float4(0.0);\n"
     "    for (uint s = 0; s < ns; ++s) {\n"
     "        acc += ms_tex.read(gid, s);\n"
     "    }\n"
     "    return acc / float(max(ns, 1u));\n"
     "}\n"
     "struct ClearColorU { float4 color; };\n"
     "fragment float4 solid_clear_fs(ResolveVSOut in [[stage_in]], constant ClearColorU& u [[buffer(0)]]) {\n"
     "    return u.color;\n"
     "}\n"
     "struct FlipVSOut { float4 pos [[position]]; float2 uv; };\n"
     "vertex FlipVSOut iosurf_flip_vs(uint vid [[vertex_id]]) {\n"
     "    FlipVSOut out;\n"
     "    float2 uv = float2(float((vid << 1) & 2), float(vid & 2));\n"
     "    out.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);\n"
     "    out.uv = float2(uv.x, 1.0 - uv.y);\n"
     "    return out;\n"
     "}\n"
     "fragment float4 iosurf_flip_fs(FlipVSOut in [[stage_in]], texture2d<float> src_tex [[texture(0)]]) {\n"
     "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);\n"
     "    return src_tex.sample(s, in.uv);\n"
     "}\n";

typedef struct {
    uint32_t min_filter;
    uint32_t mag_filter;
    uint32_t mip_filter;
    uint32_t repeat_x;
    uint32_t repeat_y;
} SamplerKey;

@interface AshenMtlTex : NSObject {
@public
    id<MTLTexture> tex;
    MTLPixelFormat pixel_format;
    int width;
    int height;
    int gpu_components;
    int dtype_code;
    int samples;
    int is_depth;
    int mip_levels;
    SamplerKey sampler_key;
    id<MTLSamplerState> cached_sampler;
}
@end
@implementation AshenMtlTex
@end

@interface AshenMtlFbo : NSObject {
@public
    AshenMtlTex* color0;
    AshenMtlTex* depth;
    int width;
    int height;
    int samples;
}
@end
@implementation AshenMtlFbo
@end

@interface AshenMtlBuf : NSObject {
@public
    id<MTLBuffer> buf;
    size_t size;
}
@end
@implementation AshenMtlBuf
@end

#define MAX_PSO_ATTRS 16
#define MAX_PSO_VBOS 4

typedef struct {
    uint32_t color0_fmt;
    uint32_t depth_fmt;
    uint32_t samples;
    uint8_t blend_enable;
    uint8_t src_rgb;
    uint8_t dst_rgb;
    uint8_t src_a;
    uint8_t dst_a;
    uint8_t num_vbos;
    uint8_t num_attrs;
    uint8_t _pad0;
    uint16_t vbo_strides[MAX_PSO_VBOS];
    uint8_t vbo_steps[MAX_PSO_VBOS];
    uint8_t attr_locs[MAX_PSO_ATTRS];
    uint8_t attr_bufs[MAX_PSO_ATTRS];
    uint16_t attr_offsets[MAX_PSO_ATTRS];
    uint8_t attr_formats[MAX_PSO_ATTRS];
} PsoKey;

@interface AshenPsoEntry : NSObject {
@public
    PsoKey key;
    id<MTLRenderPipelineState> pso;
}
@end
@implementation AshenPsoEntry
@end

@interface AshenMtlProg : NSObject {
@public
    id<MTLFunction> vs_fn;
    id<MTLFunction> fs_fn;
    int vs_has_ubo;
    int fs_has_ubo;
    NSMutableArray<AshenPsoEntry*>* pso_entries;
}
@end
@implementation AshenMtlProg
@end

@interface AshenMtlCtx : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> cmd_buf;
    id<MTLRenderCommandEncoder> render_enc;
    AshenMtlFbo* active_fbo;
    id<MTLDepthStencilState> depth_states[4];
    NSMutableDictionary<NSData*, id<MTLSamplerState>>* sampler_cache;
    id<MTLFunction> resolve_vs;
    id<MTLFunction> resolve_fs;
    id<MTLFunction> clear_fs;
    id<MTLFunction> flip_vs;
    id<MTLFunction> flip_fs;
    id<MTLRenderPipelineState> flip_bgra_pso;
    NSMutableDictionary<NSNumber*, id<MTLRenderPipelineState>>* resolve_psos;
    NSMutableDictionary<NSNumber*, id<MTLRenderPipelineState>>* clear_psos;
    uint8_t* read_scratch;
    size_t read_scratch_cap;
    int max_tex_size;
    int max_samples;
}
@end
@implementation AshenMtlCtx
- (void)dealloc {
    if (read_scratch) {
        free(read_scratch);
        read_scratch = NULL;
    }
}
@end

static void end_active_render_enc(AshenMtlCtx* ctx) {
    if (ctx->render_enc != nil) {
        [ctx->render_enc endEncoding];
        ctx->render_enc = nil;
    }
    ctx->active_fbo = nil;
}

static id<MTLCommandBuffer> ensure_cmd_buf(AshenMtlCtx* ctx) {
    if (ctx->cmd_buf == nil) {
        ctx->cmd_buf = [ctx->queue commandBuffer];
    }
    return ctx->cmd_buf;
}

static int flush_and_wait(AshenMtlCtx* ctx, char* err_buf, size_t err_cap) {
    end_active_render_enc(ctx);
    if (ctx->cmd_buf != nil) {
        id<MTLCommandBuffer> cb = ctx->cmd_buf;
        ctx->cmd_buf = nil;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            write_err(err_buf, err_cap, cb.error ? cb.error.localizedDescription : @"Metal command buffer failed");
            return -1;
        }
    }
    return 0;
}

static MTLBlendFactor map_blend_factor(int gl_factor) {
    switch (gl_factor) {
        case 0: return MTLBlendFactorZero;
        case 1: return MTLBlendFactorOne;
        case 0x0300: return MTLBlendFactorSourceColor;
        case 0x0301: return MTLBlendFactorOneMinusSourceColor;
        case 0x0302: return MTLBlendFactorSourceAlpha;
        case 0x0303: return MTLBlendFactorOneMinusSourceAlpha;
        case 0x0304: return MTLBlendFactorDestinationAlpha;
        case 0x0305: return MTLBlendFactorOneMinusDestinationAlpha;
        case 0x0306: return MTLBlendFactorDestinationColor;
        case 0x0307: return MTLBlendFactorOneMinusDestinationColor;
        default: return MTLBlendFactorOne;
    }
}

static MTLVertexFormat map_vertex_format(int fmt_code) {
    // Codes: 1..4 = float1..4, 11..14 = int1..4
    switch (fmt_code) {
        case 1: return MTLVertexFormatFloat;
        case 2: return MTLVertexFormatFloat2;
        case 3: return MTLVertexFormatFloat3;
        case 4: return MTLVertexFormatFloat4;
        case 11: return MTLVertexFormatInt;
        case 12: return MTLVertexFormatInt2;
        case 13: return MTLVertexFormatInt3;
        case 14: return MTLVertexFormatInt4;
        default: return MTLVertexFormatFloat;
    }
}

static id<MTLSamplerState> get_or_create_sampler(AshenMtlCtx* ctx, AshenMtlTex* tex) {
    if (tex->cached_sampler != nil) {
        return tex->cached_sampler;
    }
    NSData* keyData = [NSData dataWithBytes:&tex->sampler_key length:sizeof(SamplerKey)];
    id<MTLSamplerState> s = ctx->sampler_cache[keyData];
    if (s == nil) {
        MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
        sd.minFilter = (tex->sampler_key.min_filter == 0) ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
        sd.magFilter = (tex->sampler_key.mag_filter == 0) ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
        if (tex->sampler_key.mip_filter == 0 || tex->mip_levels <= 1) {
            sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
        } else if (tex->sampler_key.mip_filter == 1) {
            sd.mipFilter = MTLSamplerMipFilterNearest;
        } else {
            sd.mipFilter = MTLSamplerMipFilterLinear;
        }
        sd.sAddressMode = tex->sampler_key.repeat_x ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
        sd.tAddressMode = tex->sampler_key.repeat_y ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
        sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
        s = [ctx->device newSamplerStateWithDescriptor:sd];
        ctx->sampler_cache[keyData] = s;
    }
    tex->cached_sampler = s;
    return s;
}

static int begin_fbo_pass(
    AshenMtlCtx* ctx,
    AshenMtlFbo* fbo,
    int clear_color,
    double cr, double cg, double cb, double ca,
    int clear_depth,
    double cd,
    char* err_buf,
    size_t err_cap
) {
    end_active_render_enc(ctx);
    id<MTLCommandBuffer> cmd = ensure_cmd_buf(ctx);
    if (!cmd) {
        write_err(err_buf, err_cap, @"Failed to allocate MTLCommandBuffer");
        return -1;
    }
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    if (fbo->color0 != nil) {
        rpd.colorAttachments[0].texture = fbo->color0->tex;
        rpd.colorAttachments[0].level = 0;
        rpd.colorAttachments[0].loadAction = clear_color ? MTLLoadActionClear : MTLLoadActionLoad;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        if (clear_color) {
            rpd.colorAttachments[0].clearColor = MTLClearColorMake(cr, cg, cb, ca);
        }
    }
    if (fbo->depth != nil) {
        rpd.depthAttachment.texture = fbo->depth->tex;
        rpd.depthAttachment.level = 0;
        rpd.depthAttachment.loadAction = clear_depth ? MTLLoadActionClear : MTLLoadActionLoad;
        rpd.depthAttachment.storeAction = MTLStoreActionStore;
        if (clear_depth) {
            rpd.depthAttachment.clearDepth = cd;
        }
    }
    rpd.renderTargetWidth = (NSUInteger)fbo->width;
    rpd.renderTargetHeight = (NSUInteger)fbo->height;
    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rpd];
    if (!enc) {
        write_err(err_buf, err_cap, @"Failed to create MTLRenderCommandEncoder");
        return -1;
    }
    ctx->render_enc = enc;
    ctx->active_fbo = fbo;
    MTLViewport vp = {0.0, 0.0, (double)fbo->width, (double)fbo->height, 0.0, 1.0};
    [enc setViewport:vp];
    return 0;
}

__attribute__((visibility("default")))
void* ashen_mtl_ctx_create(char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            write_err(err_buf, err_cap, @"MTLCreateSystemDefaultDevice returned nil");
            return NULL;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            write_err(err_buf, err_cap, @"Failed to create MTLCommandQueue");
            return NULL;
        }
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> resLib = [dev newLibraryWithSource:kMsaaResolveShaderSrc options:opts error:&err];
        if (!resLib) {
            write_err(err_buf, err_cap, err ? err.localizedDescription : @"Failed to compile MSAA resolve shader");
            return NULL;
        }

        AshenMtlCtx* ctx = [[AshenMtlCtx alloc] init];
        ctx->device = dev;
        ctx->queue = q;
        ctx->sampler_cache = [[NSMutableDictionary alloc] init];
        ctx->resolve_vs = [resLib newFunctionWithName:@"msaa_resolve_vs"];
        ctx->resolve_fs = [resLib newFunctionWithName:@"msaa_resolve_fs"];
        ctx->clear_fs = [resLib newFunctionWithName:@"solid_clear_fs"];
        ctx->flip_vs = [resLib newFunctionWithName:@"iosurf_flip_vs"];
        ctx->flip_fs = [resLib newFunctionWithName:@"iosurf_flip_fs"];
        ctx->resolve_psos = [[NSMutableDictionary alloc] init];
        ctx->clear_psos = [[NSMutableDictionary alloc] init];
        ctx->max_tex_size = 16384;
        if ([dev supportsTextureSampleCount:8]) {
            ctx->max_samples = 8;
        } else if ([dev supportsTextureSampleCount:4]) {
            ctx->max_samples = 4;
        } else if ([dev supportsTextureSampleCount:2]) {
            ctx->max_samples = 2;
        } else {
            ctx->max_samples = 1;
        }

        for (int idx = 0; idx < 4; ++idx) {
            int dtest = (idx >> 1) & 1;
            int dwrite = idx & 1;
            MTLDepthStencilDescriptor* dd = [[MTLDepthStencilDescriptor alloc] init];
            if (!dtest) {
                dd.depthCompareFunction = MTLCompareFunctionAlways;
                dd.depthWriteEnabled = NO;
            } else {
                dd.depthCompareFunction = MTLCompareFunctionLess;
                dd.depthWriteEnabled = dwrite ? YES : NO;
            }
            ctx->depth_states[idx] = [dev newDepthStencilStateWithDescriptor:dd];
        }
        return (__bridge_retained void*)ctx;
    }
}

__attribute__((visibility("default")))
void ashen_mtl_ctx_info(void* ctx_ptr, char* name_buf, size_t name_cap, int* max_tex, int* max_samples) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        if (!ctx) return;
        const char* nm = [ctx->device.name UTF8String];
        if (name_buf && name_cap > 0) {
            strncpy(name_buf, nm ? nm : "Apple Metal GPU", name_cap - 1);
            name_buf[name_cap - 1] = '\0';
        }
        if (max_tex) *max_tex = ctx->max_tex_size;
        if (max_samples) *max_samples = ctx->max_samples;
    }
}

__attribute__((visibility("default")))
void ashen_mtl_ctx_release(void* ctx_ptr) {
    @autoreleasepool {
        if (!ctx_ptr) return;
        AshenMtlCtx* ctx = (__bridge_transfer AshenMtlCtx*)ctx_ptr;
        end_active_render_enc(ctx);
        ctx->cmd_buf = nil;
    }
}

__attribute__((visibility("default")))
void* ashen_mtl_prog_create(
    void* ctx_ptr,
    const char* vs_src,
    const char* vs_entry,
    int vs_has_ubo,
    const char* fs_src,
    const char* fs_entry,
    int fs_has_ubo,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSString* vsStr = [NSString stringWithUTF8String:vs_src];
        id<MTLLibrary> vsLib = [ctx->device newLibraryWithSource:vsStr options:opts error:&err];
        if (!vsLib) {
            write_err(err_buf, err_cap, err ? err.localizedDescription : @"Vertex MSL compile error");
            return NULL;
        }
        id<MTLFunction> vsFn = [vsLib newFunctionWithName:[NSString stringWithUTF8String:vs_entry]];
        if (!vsFn) {
            write_err(err_buf, err_cap, @"Vertex MSL entry point not found");
            return NULL;
        }
        NSString* fsStr = [NSString stringWithUTF8String:fs_src];
        id<MTLLibrary> fsLib = [ctx->device newLibraryWithSource:fsStr options:opts error:&err];
        if (!fsLib) {
            write_err(err_buf, err_cap, err ? err.localizedDescription : @"Fragment MSL compile error");
            return NULL;
        }
        id<MTLFunction> fsFn = [fsLib newFunctionWithName:[NSString stringWithUTF8String:fs_entry]];
        if (!fsFn) {
            write_err(err_buf, err_cap, @"Fragment MSL entry point not found");
            return NULL;
        }
        AshenMtlProg* prog = [[AshenMtlProg alloc] init];
        prog->vs_fn = vsFn;
        prog->fs_fn = fsFn;
        prog->vs_has_ubo = vs_has_ubo;
        prog->fs_has_ubo = fs_has_ubo;
        prog->pso_entries = [[NSMutableArray alloc] init];
        return (__bridge_retained void*)prog;
    }
}

__attribute__((visibility("default")))
void ashen_mtl_prog_release(void* prog_ptr) {
    @autoreleasepool {
        if (!prog_ptr) return;
        AshenMtlProg* prog = (__bridge_transfer AshenMtlProg*)prog_ptr;
        (void)prog;
    }
}

__attribute__((visibility("default")))
void* ashen_mtl_buf_create(void* ctx_ptr, const void* data, size_t size) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        size_t alloc_sz = size > 0 ? size : 16;
        id<MTLBuffer> b = nil;
        if (data != NULL && size > 0) {
            b = [ctx->device newBufferWithBytes:data length:alloc_sz options:MTLResourceStorageModeShared];
        } else {
            b = [ctx->device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        }
        if (!b) return NULL;
        AshenMtlBuf* wrap = [[AshenMtlBuf alloc] init];
        wrap->buf = b;
        wrap->size = size;
        return (__bridge_retained void*)wrap;
    }
}

__attribute__((visibility("default")))
void ashen_mtl_buf_write(void* ctx_ptr, void* buf_ptr, size_t offset, const void* data, size_t size) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        AshenMtlBuf* wrap = (__bridge AshenMtlBuf*)buf_ptr;
        if (!wrap || !data || size == 0) return;
        if (ctx->cmd_buf != nil) {
            flush_and_wait(ctx, NULL, 0);
        }
        if (offset + size <= wrap->buf.length) {
            memcpy((uint8_t*)wrap->buf.contents + offset, data, size);
        }
    }
}

__attribute__((visibility("default")))
void ashen_mtl_buf_release(void* buf_ptr) {
    @autoreleasepool {
        if (!buf_ptr) return;
        AshenMtlBuf* wrap = (__bridge_transfer AshenMtlBuf*)buf_ptr;
        (void)wrap;
    }
}

__attribute__((visibility("default")))
void* ashen_mtl_tex_create(
    void* ctx_ptr,
    int width,
    int height,
    int gpu_components,
    int dtype_code,
    int samples,
    int is_depth,
    const void* initial_data,
    size_t bytes_per_row,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        MTLPixelFormat fmt = MTLPixelFormatInvalid;
        if (is_depth) {
            fmt = MTLPixelFormatDepth32Float;
        } else if (dtype_code == 1) {
            if (gpu_components == 1) fmt = MTLPixelFormatR8Unorm;
            else if (gpu_components == 2) fmt = MTLPixelFormatRG8Unorm;
            else fmt = MTLPixelFormatRGBA8Unorm;
        } else if (dtype_code == 2) {
            if (gpu_components == 1) fmt = MTLPixelFormatR16Float;
            else if (gpu_components == 2) fmt = MTLPixelFormatRG16Float;
            else fmt = MTLPixelFormatRGBA16Float;
        } else if (dtype_code == 4) {
            if (gpu_components == 1) fmt = MTLPixelFormatR32Float;
            else if (gpu_components == 2) fmt = MTLPixelFormatRG32Float;
            else fmt = MTLPixelFormatRGBA32Float;
        }
        if (fmt == MTLPixelFormatInvalid) {
            write_err(err_buf, err_cap, @"Unsupported texture format/dtype");
            return NULL;
        }
        int eff_samples = samples > 1 ? samples : 1;
        int mips = 1;
        if (eff_samples == 1 && !is_depth && (width > 1 || height > 1)) {
            int max_dim = width > height ? width : height;
            mips = (int)floor(log2((double)max_dim)) + 1;
        }
        MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
        td.textureType = (eff_samples > 1) ? MTLTextureType2DMultisample : MTLTextureType2D;
        td.pixelFormat = fmt;
        td.width = (NSUInteger)width;
        td.height = (NSUInteger)height;
        td.sampleCount = (NSUInteger)eff_samples;
        td.mipmapLevelCount = (NSUInteger)mips;
        td.storageMode = (eff_samples > 1 || is_depth) ? MTLStorageModePrivate : MTLStorageModeShared;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

        id<MTLTexture> mt = [ctx->device newTextureWithDescriptor:td];
        if (!mt) {
            write_err(err_buf, err_cap, @"MTLDevice newTextureWithDescriptor returned nil");
            return NULL;
        }
        if (initial_data != NULL && eff_samples == 1 && !is_depth && bytes_per_row > 0) {
            [mt replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)width, (NSUInteger)height)
                  mipmapLevel:0
                    withBytes:initial_data
                  bytesPerRow:bytes_per_row];
        }
        AshenMtlTex* wrap = [[AshenMtlTex alloc] init];
        wrap->tex = mt;
        wrap->pixel_format = fmt;
        wrap->width = width;
        wrap->height = height;
        wrap->gpu_components = gpu_components;
        wrap->dtype_code = dtype_code;
        wrap->samples = eff_samples;
        wrap->is_depth = is_depth;
        wrap->mip_levels = mips;
        wrap->sampler_key.min_filter = is_depth ? 0 : 1;
        wrap->sampler_key.mag_filter = is_depth ? 0 : 1;
        wrap->sampler_key.mip_filter = 0;
        wrap->sampler_key.repeat_x = is_depth ? 0 : 1;
        wrap->sampler_key.repeat_y = is_depth ? 0 : 1;
        return (__bridge_retained void*)wrap;
    }
}

__attribute__((visibility("default")))
void ashen_mtl_tex_set_sampler(void* tex_ptr, int min_filter, int mag_filter, int mip_filter, int repeat_x, int repeat_y) {
    @autoreleasepool {
        AshenMtlTex* wrap = (__bridge AshenMtlTex*)tex_ptr;
        if (!wrap) return;
        SamplerKey nk = {
            (uint32_t)min_filter,
            (uint32_t)mag_filter,
            (uint32_t)mip_filter,
            (uint32_t)(repeat_x ? 1 : 0),
            (uint32_t)(repeat_y ? 1 : 0),
        };
        if (memcmp(&wrap->sampler_key, &nk, sizeof(SamplerKey)) != 0) {
            wrap->sampler_key = nk;
            wrap->cached_sampler = nil;
        }
    }
}

__attribute__((visibility("default")))
void ashen_mtl_tex_build_mipmaps(void* ctx_ptr, void* tex_ptr) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        AshenMtlTex* wrap = (__bridge AshenMtlTex*)tex_ptr;
        if (!ctx || !wrap || wrap->mip_levels <= 1 || wrap->samples > 1 || wrap->is_depth) return;
        end_active_render_enc(ctx);
        id<MTLCommandBuffer> cmd = ensure_cmd_buf(ctx);
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit generateMipmapsForTexture:wrap->tex];
        [blit endEncoding];
    }
}

__attribute__((visibility("default")))
void ashen_mtl_tex_release(void* tex_ptr) {
    @autoreleasepool {
        if (!tex_ptr) return;
        AshenMtlTex* wrap = (__bridge_transfer AshenMtlTex*)tex_ptr;
        (void)wrap;
    }
}

__attribute__((visibility("default")))
void* ashen_mtl_fbo_create(void* color0_ptr, void* depth_ptr, int width, int height, int samples) {
    @autoreleasepool {
        AshenMtlFbo* fbo = [[AshenMtlFbo alloc] init];
        fbo->color0 = color0_ptr ? (__bridge AshenMtlTex*)color0_ptr : nil;
        fbo->depth = depth_ptr ? (__bridge AshenMtlTex*)depth_ptr : nil;
        fbo->width = width;
        fbo->height = height;
        fbo->samples = samples > 1 ? samples : 1;
        return (__bridge_retained void*)fbo;
    }
}

__attribute__((visibility("default")))
int ashen_mtl_fbo_clear(
    void* ctx_ptr,
    void* fbo_ptr,
    int clear_color,
    double r, double g, double b, double a,
    int clear_depth,
    double depth,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        AshenMtlFbo* fbo = (__bridge AshenMtlFbo*)fbo_ptr;
        return begin_fbo_pass(ctx, fbo, clear_color, r, g, b, a, clear_depth, depth, err_buf, err_cap);
    }
}

__attribute__((visibility("default")))
int ashen_mtl_fbo_clear_rect(
    void* ctx_ptr,
    void* fbo_ptr,
    int rx, int ry, int rw, int rh,
    double r, double g, double b, double a,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        AshenMtlFbo* fbo = (__bridge AshenMtlFbo*)fbo_ptr;
        if (!ctx || !fbo || !fbo->color0) return 0;
        int x0 = rx < 0 ? 0 : rx;
        int y0 = ry < 0 ? 0 : ry;
        int x1 = (rx + rw) > fbo->width ? fbo->width : (rx + rw);
        int y1 = (ry + rh) > fbo->height ? fbo->height : (ry + rh);
        if (x1 <= x0 || y1 <= y0) return 0;
        if (ctx->render_enc == nil || ctx->active_fbo != fbo) {
            if (begin_fbo_pass(ctx, fbo, 0, 0, 0, 0, 0, 0, 1.0, err_buf, err_cap) != 0) {
                return -1;
            }
        }
        NSUInteger keyVal = ((NSUInteger)fbo->color0->pixel_format << 4) | (NSUInteger)fbo->samples;
        NSNumber* pKey = @(keyVal);
        id<MTLRenderPipelineState> pso = ctx->clear_psos[pKey];
        if (!pso) {
            NSError* err = nil;
            MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
            pd.vertexFunction = ctx->resolve_vs;
            pd.fragmentFunction = ctx->clear_fs;
            pd.rasterSampleCount = (NSUInteger)fbo->samples;
            pd.colorAttachments[0].pixelFormat = fbo->color0->pixel_format;
            if (fbo->depth != nil) {
                pd.depthAttachmentPixelFormat = fbo->depth->pixel_format;
            }
            pso = [ctx->device newRenderPipelineStateWithDescriptor:pd error:&err];
            if (!pso) {
                write_err(err_buf, err_cap, err ? err.localizedDescription : @"Failed to build rect clear PSO");
                return -1;
            }
            ctx->clear_psos[pKey] = pso;
        }
        id<MTLRenderCommandEncoder> enc = ctx->render_enc;
        MTLViewport vp = {0.0, 0.0, (double)fbo->width, (double)fbo->height, 0.0, 1.0};
        MTLScissorRect sc = {(NSUInteger)x0, (NSUInteger)y0, (NSUInteger)(x1 - x0), (NSUInteger)(y1 - y0)};
        float col[4] = {(float)r, (float)g, (float)b, (float)a};
        [enc setViewport:vp];
        [enc setScissorRect:sc];
        [enc setRenderPipelineState:pso];
        [enc setDepthStencilState:ctx->depth_states[0]];
        [enc setFragmentBytes:col length:sizeof(col) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        MTLScissorRect fullSc = {0, 0, (NSUInteger)fbo->width, (NSUInteger)fbo->height};
        [enc setScissorRect:fullSc];
        return 0;
    }
}

__attribute__((visibility("default")))
int ashen_mtl_fbo_copy(void* ctx_ptr, void* dst_fbo_ptr, void* src_fbo_ptr, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        AshenMtlFbo* dst = (__bridge AshenMtlFbo*)dst_fbo_ptr;
        AshenMtlFbo* src = (__bridge AshenMtlFbo*)src_fbo_ptr;
        if (!dst || !src || !dst->color0 || !src->color0) {
            write_err(err_buf, err_cap, @"Invalid FBO attachments in copy_framebuffer");
            return -1;
        }
        end_active_render_enc(ctx);
        id<MTLCommandBuffer> cmd = ensure_cmd_buf(ctx);
        if (src->color0->samples == 1 && dst->color0->samples == 1 &&
            src->color0->pixel_format == dst->color0->pixel_format) {
            int cw = src->width < dst->width ? src->width : dst->width;
            int ch = src->height < dst->height ? src->height : dst->height;
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromTexture:src->color0->tex
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake((NSUInteger)cw, (NSUInteger)ch, 1)
                        toTexture:dst->color0->tex
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(0, 0, 0)];
            [blit endEncoding];
            return 0;
        }
        if (src->color0->samples > 1 && dst->color0->samples == 1) {
            NSNumber* fmtKey = @((NSUInteger)dst->color0->pixel_format);
            id<MTLRenderPipelineState> pso = ctx->resolve_psos[fmtKey];
            if (!pso) {
                NSError* err = nil;
                MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
                pd.vertexFunction = ctx->resolve_vs;
                pd.fragmentFunction = ctx->resolve_fs;
                pd.rasterSampleCount = 1;
                pd.colorAttachments[0].pixelFormat = dst->color0->pixel_format;
                pso = [ctx->device newRenderPipelineStateWithDescriptor:pd error:&err];
                if (!pso) {
                    write_err(err_buf, err_cap, err ? err.localizedDescription : @"Failed to build MSAA resolve PSO");
                    return -1;
                }
                ctx->resolve_psos[fmtKey] = pso;
            }
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = dst->color0->tex;
            rpd.colorAttachments[0].level = 0;
            rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            rpd.renderTargetWidth = (NSUInteger)dst->width;
            rpd.renderTargetHeight = (NSUInteger)dst->height;
            id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rpd];
            MTLViewport vp = {0.0, 0.0, (double)dst->width, (double)dst->height, 0.0, 1.0};
            [enc setViewport:vp];
            [enc setRenderPipelineState:pso];
            [enc setFragmentTexture:src->color0->tex atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
            return 0;
        }
        write_err(err_buf, err_cap, @"Unsupported copy_framebuffer sample configuration");
        return -1;
    }
}

__attribute__((visibility("default")))
int ashen_mtl_fbo_read(
    void* ctx_ptr,
    void* fbo_ptr,
    int out_components,
    int alignment,
    void* out_buf,
    size_t out_buf_size,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        AshenMtlFbo* fbo = (__bridge AshenMtlFbo*)fbo_ptr;
        if (!fbo || !fbo->color0) {
            write_err(err_buf, err_cap, @"Framebuffer has no color attachment to read");
            return -1;
        }
        if (fbo->color0->samples > 1) {
            write_err(err_buf, err_cap, @"Cannot read directly from unresolved multisample framebuffer");
            return -1;
        }
        if (flush_and_wait(ctx, err_buf, err_cap) != 0) {
            return -1;
        }
        AshenMtlTex* tex = fbo->color0;
        size_t elem_sz = (size_t)tex->dtype_code;
        size_t gpu_row_bytes = (size_t)tex->width * (size_t)tex->gpu_components * elem_sz;
        size_t raw_out_row = (size_t)tex->width * (size_t)out_components * elem_sz;
        size_t align = alignment > 1 ? (size_t)alignment : 1;
        size_t aligned_out_row = ((raw_out_row + align - 1) / align) * align;
        if (out_buf_size < aligned_out_row * (size_t)tex->height) {
            write_err(err_buf, err_cap, @"Output buffer too small for fbo_read");
            return -1;
        }
        if (out_components == tex->gpu_components && aligned_out_row == gpu_row_bytes) {
            [tex->tex getBytes:out_buf
                   bytesPerRow:gpu_row_bytes
                    fromRegion:MTLRegionMake2D(0, 0, (NSUInteger)tex->width, (NSUInteger)tex->height)
                   mipmapLevel:0];
            return 0;
        }
        size_t needed_scratch = gpu_row_bytes * (size_t)tex->height;
        if (ctx->read_scratch_cap < needed_scratch) {
            uint8_t* nb = (uint8_t*)realloc(ctx->read_scratch, needed_scratch);
            if (!nb) {
                write_err(err_buf, err_cap, @"Out of memory allocating readback scratch");
                return -1;
            }
            ctx->read_scratch = nb;
            ctx->read_scratch_cap = needed_scratch;
        }
        [tex->tex getBytes:ctx->read_scratch
               bytesPerRow:gpu_row_bytes
                fromRegion:MTLRegionMake2D(0, 0, (NSUInteger)tex->width, (NSUInteger)tex->height)
               mipmapLevel:0];

        if (elem_sz == 1 && tex->gpu_components == 4 && out_components == 3 && aligned_out_row == raw_out_row) {
            const uint8_t* src_p = ctx->read_scratch;
            uint8_t* dst_p = (uint8_t*)out_buf;
            size_t total_px = (size_t)tex->width * (size_t)tex->height;
            size_t i = 0;
#ifdef __aarch64__
            for (; i + 16 <= total_px; i += 16) {
                uint8x16x4_t rgba = vld4q_u8(src_p + i * 4);
                uint8x16x3_t rgb;
                rgb.val[0] = rgba.val[0];
                rgb.val[1] = rgba.val[1];
                rgb.val[2] = rgba.val[2];
                vst3q_u8(dst_p + i * 3, rgb);
            }
#endif
            for (; i < total_px; ++i) {
                dst_p[i * 3 + 0] = src_p[i * 4 + 0];
                dst_p[i * 3 + 1] = src_p[i * 4 + 1];
                dst_p[i * 3 + 2] = src_p[i * 4 + 2];
            }
            return 0;
        }

        // General row/channel conversion path
        int copy_ch = out_components < tex->gpu_components ? out_components : tex->gpu_components;
        memset(out_buf, 0, aligned_out_row * (size_t)tex->height);
        for (int y = 0; y < tex->height; ++y) {
            const uint8_t* srow = ctx->read_scratch + (size_t)y * gpu_row_bytes;
            uint8_t* drow = (uint8_t*)out_buf + (size_t)y * aligned_out_row;
            for (int x = 0; x < tex->width; ++x) {
                memcpy(
                    drow + (size_t)x * (size_t)out_components * elem_sz,
                    srow + (size_t)x * (size_t)tex->gpu_components * elem_sz,
                    (size_t)copy_ch * elem_sz
                );
                if (out_components == 4 && tex->gpu_components < 4 && elem_sz == 1) {
                    drow[(size_t)x * 4 + 3] = 255;
                }
            }
        }
        return 0;
    }
}

__attribute__((visibility("default")))
void ashen_mtl_fbo_release(void* fbo_ptr) {
    @autoreleasepool {
        if (!fbo_ptr) return;
        AshenMtlFbo* fbo = (__bridge_transfer AshenMtlFbo*)fbo_ptr;
        (void)fbo;
    }
}

__attribute__((visibility("default")))
int ashen_mtl_draw(
    void* ctx_ptr,
    void* fbo_ptr,
    void* prog_ptr,
    int vp_x, int vp_y, int vp_w, int vp_h,
    int depth_test, int depth_write,
    int blend_enable, int src_rgb, int dst_rgb, int src_a, int dst_a,
    const void* ubo_bytes, size_t ubo_size,
    int num_tex, const int* vs_slots, const int* fs_slots, void* const* tex_ptrs,
    int num_vbos, void* const* vbo_ptrs, const int* vbo_strides, const int* vbo_steps,
    int num_attrs, const int* attr_locs, const int* attr_bufs, const int* attr_offsets, const int* attr_formats,
    int prim_mode, int vertex_start, int vertex_count, int instance_count,
    char* err_buf, size_t err_cap
) {
    @autoreleasepool {
        if (vertex_count <= 0 || instance_count <= 0) return 0;
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        AshenMtlFbo* fbo = (__bridge AshenMtlFbo*)fbo_ptr;
        AshenMtlProg* prog = (__bridge AshenMtlProg*)prog_ptr;
        if (!ctx || !fbo || !prog) {
            write_err(err_buf, err_cap, @"Null context, framebuffer, or program in ashen_mtl_draw");
            return -1;
        }
        if (ctx->render_enc == nil || ctx->active_fbo != fbo) {
            if (begin_fbo_pass(ctx, fbo, 0, 0, 0, 0, 0, 0, 1.0, err_buf, err_cap) != 0) {
                return -1;
            }
        }
        PsoKey pkey;
        memset(&pkey, 0, sizeof(PsoKey));
        pkey.color0_fmt = fbo->color0 ? (uint32_t)fbo->color0->pixel_format : 0;
        pkey.depth_fmt = fbo->depth ? (uint32_t)fbo->depth->pixel_format : 0;
        pkey.samples = (uint32_t)fbo->samples;
        pkey.blend_enable = (uint8_t)((blend_enable && fbo->color0 != nil) ? 1 : 0);
        if (pkey.blend_enable) {
            // Map GL enum into compact code for PsoKey? Wait: store mapped MTLBlendFactor directly so 0x0302 fits in uint8_t!
            pkey.src_rgb = (uint8_t)map_blend_factor(src_rgb);
            pkey.dst_rgb = (uint8_t)map_blend_factor(dst_rgb);
            pkey.src_a = (uint8_t)map_blend_factor(src_a);
            pkey.dst_a = (uint8_t)map_blend_factor(dst_a);
        }
        int nv = num_vbos > MAX_PSO_VBOS ? MAX_PSO_VBOS : num_vbos;
        int na = num_attrs > MAX_PSO_ATTRS ? MAX_PSO_ATTRS : num_attrs;
        pkey.num_vbos = (uint8_t)nv;
        pkey.num_attrs = (uint8_t)na;
        for (int b = 0; b < nv; ++b) {
            pkey.vbo_strides[b] = (uint16_t)vbo_strides[b];
            pkey.vbo_steps[b] = (uint8_t)(vbo_steps[b] ? 1 : 0);
        }
        for (int a = 0; a < na; ++a) {
            pkey.attr_locs[a] = (uint8_t)attr_locs[a];
            pkey.attr_bufs[a] = (uint8_t)attr_bufs[a];
            pkey.attr_offsets[a] = (uint16_t)attr_offsets[a];
            pkey.attr_formats[a] = (uint8_t)attr_formats[a];
        }

        // Note: in get_or_create_pso, since pkey.src_rgb already holds MTLBlendFactor, pass directly!
        id<MTLRenderPipelineState> pso = nil;
        for (AshenPsoEntry* entry in prog->pso_entries) {
            if (memcmp(&entry->key, &pkey, sizeof(PsoKey)) == 0) {
                pso = entry->pso;
                break;
            }
        }
        if (!pso) {
            MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
            pd.vertexFunction = prog->vs_fn;
            pd.fragmentFunction = prog->fs_fn;
            pd.rasterSampleCount = (NSUInteger)pkey.samples;
            if (pkey.color0_fmt != 0) {
                pd.colorAttachments[0].pixelFormat = (MTLPixelFormat)pkey.color0_fmt;
                if (pkey.blend_enable) {
                    pd.colorAttachments[0].blendingEnabled = YES;
                    pd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
                    pd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
                    pd.colorAttachments[0].sourceRGBBlendFactor = (MTLBlendFactor)pkey.src_rgb;
                    pd.colorAttachments[0].destinationRGBBlendFactor = (MTLBlendFactor)pkey.dst_rgb;
                    pd.colorAttachments[0].sourceAlphaBlendFactor = (MTLBlendFactor)pkey.src_a;
                    pd.colorAttachments[0].destinationAlphaBlendFactor = (MTLBlendFactor)pkey.dst_a;
                }
            }
            if (pkey.depth_fmt != 0) {
                pd.depthAttachmentPixelFormat = (MTLPixelFormat)pkey.depth_fmt;
            }
            if (pkey.num_attrs > 0 && pkey.num_vbos > 0) {
                MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
                for (int b = 0; b < (int)pkey.num_vbos; ++b) {
                    NSUInteger bidx = (NSUInteger)(16 + b);
                    vd.layouts[bidx].stride = (NSUInteger)pkey.vbo_strides[b];
                    vd.layouts[bidx].stepFunction = pkey.vbo_steps[b] ? MTLVertexStepFunctionPerInstance : MTLVertexStepFunctionPerVertex;
                    vd.layouts[bidx].stepRate = 1;
                }
                for (int a = 0; a < (int)pkey.num_attrs; ++a) {
                    NSUInteger loc = (NSUInteger)pkey.attr_locs[a];
                    vd.attributes[loc].format = map_vertex_format(pkey.attr_formats[a]);
                    vd.attributes[loc].offset = (NSUInteger)pkey.attr_offsets[a];
                    vd.attributes[loc].bufferIndex = (NSUInteger)(16 + pkey.attr_bufs[a]);
                }
                pd.vertexDescriptor = vd;
            }
            NSError* err = nil;
            pso = [ctx->device newRenderPipelineStateWithDescriptor:pd error:&err];
            if (!pso) {
                write_err(err_buf, err_cap, err ? err.localizedDescription : @"Failed to build MTLRenderPipelineState");
                return -1;
            }
            AshenPsoEntry* ent = [[AshenPsoEntry alloc] init];
            ent->key = pkey;
            ent->pso = pso;
            [prog->pso_entries addObject:ent];
        }

        id<MTLRenderCommandEncoder> enc = ctx->render_enc;
        // Convert OpenGL bottom-left viewport (vp_x, vp_y, vp_w, vp_h) to Metal top-left origin:
        // Notice: with --flip-vert-y, y_gl=-1 -> y_mtl=+1 -> Metal originY.
        // In OpenGL, vp_y=0 is bottom; in our Metal texture layout row 0 IS y_gl=-1, so Metal originY = vp_y!
        MTLViewport vp = {(double)vp_x, (double)vp_y, (double)vp_w, (double)vp_h, 0.0, 1.0};
        [enc setViewport:vp];
        [enc setRenderPipelineState:pso];

        int ds_idx = 0;
        if (fbo->depth != nil && depth_test) {
            ds_idx = 2 | (depth_write ? 1 : 0);
        }
        [enc setDepthStencilState:ctx->depth_states[ds_idx]];

        if (ubo_bytes != NULL && ubo_size > 0) {
            if (prog->vs_has_ubo) {
                [enc setVertexBytes:ubo_bytes length:ubo_size atIndex:0];
            }
            if (prog->fs_has_ubo) {
                [enc setFragmentBytes:ubo_bytes length:ubo_size atIndex:0];
            }
        }

        for (int t = 0; t < num_tex; ++t) {
            AshenMtlTex* tw = (__bridge AshenMtlTex*)tex_ptrs[t];
            if (!tw) continue;
            id<MTLSamplerState> samp = get_or_create_sampler(ctx, tw);
            int fs_s = fs_slots[t];
            if (fs_s >= 0) {
                [enc setFragmentTexture:tw->tex atIndex:(NSUInteger)fs_s];
                [enc setFragmentSamplerState:samp atIndex:(NSUInteger)fs_s];
            }
            int vs_s = vs_slots[t];
            if (vs_s >= 0) {
                [enc setVertexTexture:tw->tex atIndex:(NSUInteger)vs_s];
                [enc setVertexSamplerState:samp atIndex:(NSUInteger)vs_s];
            }
        }

        for (int b = 0; b < nv; ++b) {
            AshenMtlBuf* bw = (__bridge AshenMtlBuf*)vbo_ptrs[b];
            if (bw) {
                [enc setVertexBuffer:bw->buf offset:0 atIndex:(NSUInteger)(16 + b)];
            }
        }

        MTLPrimitiveType mtl_prim = MTLPrimitiveTypeTriangle;
        if (prim_mode == 1) mtl_prim = MTLPrimitiveTypeLine;
        else if (prim_mode == 0) mtl_prim = MTLPrimitiveTypePoint;
        else if (prim_mode == 5) mtl_prim = MTLPrimitiveTypeTriangleStrip;

        [enc drawPrimitives:mtl_prim
                vertexStart:(NSUInteger)vertex_start
                vertexCount:(NSUInteger)vertex_count
              instanceCount:(NSUInteger)instance_count];
        return 0;
    }
}


@interface AshenMtlVideoWriter : NSObject {
@public
    AshenMtlCtx* ctx;
    CVMetalTextureCacheRef tex_cache;
    AVAssetWriter* writer;
    AVAssetWriterInput* input;
    AVAssetWriterInputPixelBufferAdaptor* adaptor;
    int width;
    int height;
    int32_t fps_timescale;
    int64_t frame_duration;
    BOOL closed;
}
@end
@implementation AshenMtlVideoWriter
- (void)dealloc {
    if (tex_cache) {
        CFRelease(tex_cache);
        tex_cache = NULL;
    }
}
@end

__attribute__((visibility("default")))
void* ashen_mtl_vid_open(
    void* ctx_ptr,
    const char* out_path,
    const char* codec_str,
    int width,
    int height,
    double fps,
    int crf,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        AshenMtlCtx* ctx = (__bridge AshenMtlCtx*)ctx_ptr;
        if (!ctx || !out_path || !codec_str) {
            write_err(err_buf, err_cap, @"Invalid arguments to ashen_mtl_vid_open");
            return NULL;
        }
        if (ctx->flip_bgra_pso == nil) {
            NSError* pErr = nil;
            MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
            pd.vertexFunction = ctx->flip_vs;
            pd.fragmentFunction = ctx->flip_fs;
            pd.rasterSampleCount = 1;
            pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            ctx->flip_bgra_pso = [ctx->device newRenderPipelineStateWithDescriptor:pd error:&pErr];
            if (!ctx->flip_bgra_pso) {
                write_err(err_buf, err_cap, pErr ? pErr.localizedDescription : @"Failed to build IOSurface BGRA flip PSO");
                return NULL;
            }
        }
        CVMetalTextureCacheRef tcache = NULL;
        CVReturn cr = CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, ctx->device, NULL, &tcache);
        if (cr != kCVReturnSuccess || !tcache) {
            write_err(err_buf, err_cap, @"CVMetalTextureCacheCreate failed");
            return NULL;
        }

        NSString* pathStr = [NSString stringWithUTF8String:out_path];
        NSURL* url = [NSURL fileURLWithPath:pathStr];
        [[NSFileManager defaultManager] removeItemAtURL:url error:nil];

        BOOL isProRes = (strcmp(codec_str, "prores_videotoolbox") == 0);
        BOOL isHEVC = (strcmp(codec_str, "hevc_videotoolbox") == 0);
        AVFileType fileType = isProRes ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4;
        NSError* err = nil;
        AVAssetWriter* writer = [[AVAssetWriter alloc] initWithURL:url fileType:fileType error:&err];
        if (!writer) {
            CFRelease(tcache);
            write_err(err_buf, err_cap, err ? err.localizedDescription : @"Failed to initialize AVAssetWriter");
            return NULL;
        }
        writer.shouldOptimizeForNetworkUse = YES;

        AVVideoCodecType avCodec = isProRes ? AVVideoCodecTypeAppleProRes422 : (isHEVC ? AVVideoCodecTypeHEVC : AVVideoCodecTypeH264);
        NSMutableDictionary* compProps = [NSMutableDictionary dictionary];
        if (!isProRes) {
            double q = 1.0 - ((double)crf * 0.016);
            if (q < 0.10) q = 0.10;
            if (q > 0.98) q = 0.98;
            compProps[AVVideoQualityKey] = @(q);
            if (!isHEVC) {
                compProps[AVVideoProfileLevelKey] = AVVideoProfileLevelH264HighAutoLevel;
            }
        }
        NSDictionary* colorProps = @{
            AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
            AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
        };
        NSDictionary* videoSettings = @{
            AVVideoCodecKey: avCodec,
            AVVideoWidthKey: @(width),
            AVVideoHeightKey: @(height),
            AVVideoColorPropertiesKey: colorProps,
            AVVideoCompressionPropertiesKey: compProps,
        };
        AVAssetWriterInput* input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:videoSettings];
        input.expectsMediaDataInRealTime = NO;
        if (![writer canAddInput:input]) {
            CFRelease(tcache);
            write_err(err_buf, err_cap, @"AVAssetWriter cannot add video input for requested dimensions/codec");
            return NULL;
        }

        NSDictionary* pbAttrs = @{
            (NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (NSString*)kCVPixelBufferWidthKey: @(width),
            (NSString*)kCVPixelBufferHeightKey: @(height),
            (NSString*)kCVPixelBufferMetalCompatibilityKey: @YES,
            (NSString*)kCVPixelBufferIOSurfacePropertiesKey: @{},
        };
        AVAssetWriterInputPixelBufferAdaptor* adaptor =
            [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                                                             sourcePixelBufferAttributes:pbAttrs];
        [writer addInput:input];
        if (![writer startWriting]) {
            CFRelease(tcache);
            write_err(err_buf, err_cap, writer.error ? writer.error.localizedDescription : @"AVAssetWriter startWriting failed");
            return NULL;
        }
        [writer startSessionAtSourceTime:kCMTimeZero];

        AshenMtlVideoWriter* vw = [[AshenMtlVideoWriter alloc] init];
        vw->ctx = ctx;
        vw->tex_cache = tcache;
        vw->writer = writer;
        vw->input = input;
        vw->adaptor = adaptor;
        vw->width = width;
        vw->height = height;
        int32_t ts = (int32_t)llround(fps * 1000.0);
        if (ts < 1000) ts = 24000;
        vw->fps_timescale = ts;
        vw->frame_duration = 1000;
        vw->closed = NO;
        return (__bridge_retained void*)vw;
    }
}

__attribute__((visibility("default")))
int ashen_mtl_vid_append_fbo(
    void* writer_ptr,
    void* fbo_ptr,
    int64_t frame_index,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        AshenMtlVideoWriter* vw = (__bridge AshenMtlVideoWriter*)writer_ptr;
        AshenMtlFbo* fbo = (__bridge AshenMtlFbo*)fbo_ptr;
        if (!vw || vw->closed || !fbo || !fbo->color0) {
            write_err(err_buf, err_cap, @"Invalid video writer or framebuffer in ashen_mtl_vid_append_fbo");
            return -1;
        }
        AshenMtlCtx* ctx = vw->ctx;
        end_active_render_enc(ctx);

        while (!vw->input.readyForMoreMediaData) {
            if (vw->writer.status == AVAssetWriterStatusFailed) {
                write_err(err_buf, err_cap, vw->writer.error ? vw->writer.error.localizedDescription : @"AVAssetWriter failed while waiting");
                return -1;
            }
            usleep(200);
        }

        CVPixelBufferPoolRef pool = vw->adaptor.pixelBufferPool;
        if (!pool) {
            write_err(err_buf, err_cap, @"AVAssetWriterInputPixelBufferAdaptor pixelBufferPool is nil");
            return -1;
        }
        CVPixelBufferRef px = NULL;
        CVReturn cr = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &px);
        if (cr != kCVReturnSuccess || !px) {
            write_err(err_buf, err_cap, @"CVPixelBufferPoolCreatePixelBuffer failed");
            return -1;
        }
        CVMetalTextureRef cvTex = NULL;
        cr = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            vw->tex_cache,
            px,
            NULL,
            MTLPixelFormatBGRA8Unorm,
            (size_t)vw->width,
            (size_t)vw->height,
            0,
            &cvTex
        );
        if (cr != kCVReturnSuccess || !cvTex) {
            CVPixelBufferRelease(px);
            write_err(err_buf, err_cap, @"CVMetalTextureCacheCreateTextureFromImage failed");
            return -1;
        }
        id<MTLTexture> dstTex = CVMetalTextureGetTexture(cvTex);

        id<MTLCommandBuffer> cb = ensure_cmd_buf(ctx);
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = dstTex;
        rpd.colorAttachments[0].level = 0;
        rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.renderTargetWidth = (NSUInteger)vw->width;
        rpd.renderTargetHeight = (NSUInteger)vw->height;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        MTLViewport vp = {0.0, 0.0, (double)vw->width, (double)vw->height, 0.0, 1.0};
        [enc setViewport:vp];
        [enc setRenderPipelineState:ctx->flip_bgra_pso];
        [enc setFragmentTexture:fbo->color0->tex atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];

        ctx->cmd_buf = nil;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            CFRelease(cvTex);
            CVPixelBufferRelease(px);
            write_err(err_buf, err_cap, cb.error ? cb.error.localizedDescription : @"Metal command buffer failed during IOSurface blit");
            return -1;
        }

        CMTime pts = CMTimeMake(frame_index * vw->frame_duration, vw->fps_timescale);
        BOOL ok = [vw->adaptor appendPixelBuffer:px withPresentationTime:pts];
        CFRelease(cvTex);
        CVPixelBufferRelease(px);
        CVMetalTextureCacheFlush(vw->tex_cache, 0);
        if (!ok) {
            write_err(err_buf, err_cap, vw->writer.error ? vw->writer.error.localizedDescription : @"AVAssetWriter appendPixelBuffer failed");
            return -1;
        }
        return 0;
    }
}

__attribute__((visibility("default")))
int ashen_mtl_vid_close(
    void* writer_ptr,
    int abort_flag,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!writer_ptr) return 0;
        AshenMtlVideoWriter* vw = (__bridge_transfer AshenMtlVideoWriter*)writer_ptr;
        if (vw->closed) return 0;
        vw->closed = YES;
        if (abort_flag) {
            [vw->writer cancelWriting];
            return 0;
        }
        [vw->input markAsFinished];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [vw->writer finishWritingWithCompletionHandler:^{
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (vw->writer.status != AVAssetWriterStatusCompleted) {
            write_err(err_buf, err_cap, vw->writer.error ? vw->writer.error.localizedDescription : @"AVAssetWriter finishWriting failed");
            return -1;
        }
        return 0;
    }
}
