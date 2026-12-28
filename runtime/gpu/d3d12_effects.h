// The parts of the Direct3D 12 renderer that draw a title's own effects (gpu/backend.h's kClear* values and g_*): the
// shadow picture's depth, ambient occlusion, clouds and their shade, reflections, depth of field, SMAA, the title's
// pictures and screenshots. Part of gpu/d3d12.cpp, which includes it once, inside its namespace, after its class.

// the title's shadow picture: a colour target of the size it names for g_boost, made larger or not
bool ShadowPicture(const Target& t) {
    return !t.depth && !t.sun && t.gw && t.gw == t.gh && t.gw == g_boost_size.load(std::memory_order_relaxed);
}

constexpr uint32_t kSunSize = 4096;  // the most texels across the shadow picture's depth

// The shadow picture's depth (d3d::SunShadows): where a draw into the picture's colour target rt goes while the title
// asks for it, with no colour. Depth targets of the renderer's own, no larger than kSunSize across (the colour
// picture is made up to twice that, to be read sharp; a depth compared over a box of texels need not be). The
// frame's first use starts its picture (SunBegin), and a clear of the picture starts it again. Null while the title
// does not ask for it this frame, or it could not be made.
Target* D3D12Backend::SunDepth(Target& rt, bool clear) {
    if (!sun_on_ || sun_failed_ || !ShadowPicture(rt) || rt.samples > 1) return nullptr;
    if (!MakeSunDepth(sun_w_, rt) || (sun_keep_ == kSunStill && !MakeSunDepth(sun_k_[1 - sun_kept_i_], rt))) {
        sun_failed_ = true;
        LOGE("d3d12: no depth for the shadow picture: its shadows are its silhouettes");
        return nullptr;
    }
    if (clear || !sun_begun_) SunBegin();
    return sun_keep_ == kSunStill ? &sun_k_[1 - sun_kept_i_] : &sun_w_;
}

// t as the picture rt's depth, made if it is not or the picture has another size; false if it could not be
bool D3D12Backend::MakeSunDepth(Target& t, const Target& rt) {
    uint32_t w = std::min(rt.w, kSunSize), h = std::min(rt.h, kSunSize);
    if (t.res && t.w == w && t.h == h) return true;
    if (t.res) DropSunDepth();  // all of them: a kept part of another size is no use
    t = Target{};
    t.depth = true;
    t.sun = true;
    t.gw = rt.gw, t.gh = rt.gh, t.w = w, t.h = h, t.data = rt.data;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(kSunDepthTypeless, t.w, t.h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = kSunDepthFormat;
    cv.DepthStencil.Depth = kDepthFar;
    t.state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    if (free_dsv_.empty() ||
        FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.state, &cv, IID_PPV_ARGS(&t.res)))) {
        t = Target{};
        return false;
    }
    t.view = free_dsv_.back();
    free_dsv_.pop_back();
    D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
    dv.Format = kSunDepthFormat;
    dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    D3D12_CPU_DESCRIPTOR_HANDLE dh = Cpu(dsv_heap_.Get(), t.view, dsv_inc_);
    dev_->CreateDepthStencilView(t.res.Get(), &dv, dh);
    cl_->ClearDepthStencilView(dh, D3D12_CLEAR_FLAG_DEPTH, kDepthFar, 0, 0, nullptr);
    if (&t == &sun_w_) LOGR("d3d12: the shadow picture keeps its depth, %ux%u", t.w, t.h);
    return true;
}

// This frame's shadow picture started, by what the title said its draws will be (d3d::SunPicture::keep): all of it or
// only what moves, into the picture the world reads, cleared for all of it and for what moves a copy of the kept part;
// or what does not move, or a share of it, into the part being made, cleared when its number is new, the picture the
// world reads left as the last frame had it. The part being made becomes the kept one when a frame asks for it.
void D3D12Backend::SunBegin() {
    sun_begun_ = true;
    sun_drawn_ = true;
    auto clear = [&](Target& t) {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.view, dsv_inc_), D3D12_CLEAR_FLAG_DEPTH, kDepthFar, 0, 0, nullptr);
    };
    if (sun_keep_ == kSunStill) {
        int made = 1 - sun_kept_i_;
        if (sun_k_id_[made] != sun_id_) {
            clear(sun_k_[made]);
            sun_k_id_[made] = sun_id_;
        }
        return;
    }
    if (sun_keep_ == kSunMoving) {
        if (sun_k_id_[sun_kept_i_] != sun_id_ && sun_k_id_[1 - sun_kept_i_] == sun_id_) sun_kept_i_ = 1 - sun_kept_i_;
        Target& kept = sun_k_[sun_kept_i_];
        if (kept.res && sun_k_id_[sun_kept_i_] == sun_id_) {
            // what moves alone in the picture the world reads, the kept part read beside it: no copy of it
            clear(sun_w_);
            sun_two_ = true;
            if (!sun_kept_) {
                sun_kept_ = true;
                LOGR("d3d12: the shadow picture's still part is kept between frames, read beside what moves");
            }
            return;
        }
        g_sun_static_lost.fetch_add(1, std::memory_order_relaxed);  // the title draws that part again
    }
    clear(sun_w_);
    sun_two_ = false;
}

// The kept part to read beside the picture the world reads, ready to be read; null while that picture holds everything.
// (In a frame that only adds to the part being made, kSunStill, both are as the last frame left them.)
ID3D12Resource* D3D12Backend::SunKept() {
    Target& kept = sun_k_[sun_kept_i_];
    if (!sun_two_ || !kept.res) return nullptr;
    Transition(kept.res.Get(), kept.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return kept.res.Get();
}

void D3D12Backend::DropSunDepth() {
    for (Target* t : {&sun_w_, &sun_k_[0], &sun_k_[1]}) {
        if (!t->res) continue;
        if (bound_ds_ == t) bound_rt_ = bound_ds_ = nullptr;
        free_dsv_.push_back(t->view);
        CurrentFrame().garbage.push_back(t->res);
        *t = Target{};
    }
    sun_k_id_[0] = sun_k_id_[1] = -1;
    sun_two_ = false;
}

// a GPU copy of the title's picture, made once for each picture it hands out
const Tex* D3D12Backend::OverrideTexture(std::shared_ptr<const texture_override::Picture> pic) {
    auto it = override_textures_.find(pic.get());
    if (it == override_textures_.end()) {
        texturedumper::Image img;
        img.format = DXGI_FORMAT_B8G8R8A8_UNORM;
        img.width = pic->width;
        img.height = pic->height;
        img.levels.resize(1);
        img.levels[0].pitch = pic->width * 4;
        img.levels[0].px.resize(pic->argb.size() * 4);
        std::memcpy(img.levels[0].px.data(), pic->argb.data(), img.levels[0].px.size());  // 0xAARRGGBB is BGRA in memory
        const texture_override::Picture* id = pic.get();
        it = override_textures_.emplace(id, std::make_pair(std::move(pic), Tex{})).first;
        CreatePackTexture(it->second.second, img);
    }
    return it->second.second.res ? &it->second.second : nullptr;
}

// a Clear that is not one: a frame's values for one of the effects, count rects of floats
void D3D12Backend::EffectClear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags) {
    if (flags & kClearSun) {
        if (count == kSunRects && rects) {
            float p[4 * kSunRects];
            std::memcpy(p, rects, sizeof(p));
            std::memcpy(sun_, p, sizeof(sun_));
            sun_keep_ = int(p[20]);
            sun_id_ = int(p[21]);
            sun_on_ = true;
            sun_begun_ = false;
        }
        return;
    }
    if (flags & kClearSunView) {
        if (count == kSunViewRects && rects) {
            std::memcpy(sun_view_, rects, sizeof(sun_view_));
            sun_view_on_ = true;
        }
        return;
    }
    if (flags & kClearSky) {
        if (count == kSkyRects && rects) {
            sky_v_ = {};
            std::memcpy(sky_v_.p, rects, sizeof(sky_v_.p));
            sky_v_.sent = presents_;
        }
        return;
    }
    if (flags & kClearMirror) {
        if (count == kMirrorRects && rects) {
            // a new frame's view: the one before becomes the last
            if (mirror_v_[0].sent != presents_) mirror_v_[1] = mirror_v_[0];
            mirror_v_[0] = {};
            std::memcpy(mirror_v_[0].p, rects, sizeof(mirror_v_[0].p));
            mirror_v_[0].sent = presents_;
            mirror_ok_ = false;
        }
        return;
    }
    if (flags & kClearOcclusion) {
        if (count == kOcclusionRects && rects) {
            float p[4 * kOcclusionRects];
            std::memcpy(p, rects, sizeof(p));
            Occlusion(s, p);
        }
        return;
    }
    if (flags & kClearShade) {
        if (count == kShadeRects && rects) {
            float p[4 * kShadeRects];
            std::memcpy(p, rects, sizeof(p));
            CloudShade(s, p);
        }
        return;
    }
}

// A mirroring draw of the frame's scene (stage 0's texture marked, bound_rt_ and bound_ds_ its targets): whether it
// gets its second draw. The frame's first such draw says where the view lies in the target (the title's Reflections
// call comes before the scene has set its viewport) and fills the constants; the answer holds for the frame.
// It takes the last frame's view, the copies made of that frame and the same viewport in both; a water drawn whole
// (d3d::Water) is drawn without them too, with the sky's colour for its mirror.
bool D3D12Backend::MirrorReady(const State& s) {
    MirrorView& now = mirror_v_[0];
    if (now.sent != presents_ || mirror_failed_) return false;
    Target* rt = bound_rt_;
    if (!rt || !bound_ds_ || rt->gw != guest_w_ || rt->gh != guest_h_) return false;
    mirror_seen_ = presents_;
    if (now.placed) return mirror_ok_;
    const Viewport& v = s.viewport;
    float sc = float(rt->w) / float(rt->gw);
    float x0 = std::clamp(std::floor(float(v.x) * sc), 0.0f, float(rt->w));
    float y0 = std::clamp(std::floor(float(v.y) * sc), 0.0f, float(rt->h));
    float x1 = std::clamp(std::floor(float(v.x + v.w) * sc), 0.0f, float(rt->w));
    float y1 = std::clamp(std::floor(float(v.y + v.h) * sc), 0.0f, float(rt->h));
    if (x1 <= x0 || y1 <= y0 || v.max_z <= v.min_z) return false;
    const float* p = now.p;
    float zr = v.max_z - v.min_z;
    now.vp[0] = x0, now.vp[1] = y0, now.vp[2] = x1 - x0, now.vp[3] = y1 - y0;
    // (as Occlusion: the title's depth is 1 - the stored one)
    now.zp[0] = p[4] * zr;
    now.zp[1] = float(1.0 - (double(v.min_z) + double(p[5]) * double(zr)));
    now.placed = true;
    mirror_ok_ = false;
    const MirrorView& was = mirror_v_[1];
    bool last = was.placed && was.sent + 1 == presents_ && !std::memcmp(was.vp, now.vp, sizeof(now.vp));
    bool copies = mirror_c_ && mirror_z_ && mirror_kept_ + 1 == presents_ && mirror_w_ == rt->w && mirror_h_ == rt->h &&
                  mirror_fmt_ == rt->fmt;
    bool whole = p[23] > 0;
    mirror_read_ = last && copies;
    if (!mirror_read_ && !whole) return false;
    if (!mirror_ph_) {
        mirror_ph_ = shaders_.Register(MirrorHlsl(), "main", "ps_5_0");
        LOGR("d3d12: %s, from the last frame's picture, %ux%u", whole ? "new water on, its mirror" : "reflections on",
             rt->w, rt->h);
    }
    // the view matrices' rows (the world's axes in view space) and places; with no last frame to read, this one's
    // stands in its place and the shader is told not to read
    const MirrorView& from = mirror_read_ ? was : now;
    const float* a = p + 8;
    const float* b = from.p + 8;
    const float* t = p + 17;
    const float* u = from.p + 17;
    float (*m)[4] = mirror_;
    for (int i = 0; i < 4; i++) m[0][i] = p[i], m[2][i] = from.p[i];
    m[1][0] = now.zp[0], m[1][1] = now.zp[1], m[1][2] = p[6], m[1][3] = p[7];
    m[3][0] = from.zp[0], m[3][1] = from.zp[1], m[3][2] = mirror_read_ ? 1.0f : 0.0f, m[3][3] = 0;
    // this view to the world (the rotation's transpose), the world to the last view
    for (int j = 0; j < 3; j++) {
        float place = u[j];
        for (int c = 0; c < 3; c++) {
            float e = a[0 + c] * b[0 + j] + a[3 + c] * b[3 + j] + a[6 + c] * b[6 + j];
            m[4 + j][c] = e;
            place -= t[c] * e;
        }
        m[4 + j][3] = place;
    }
    // (with w the dot with (position, 1) is the height in the world)
    for (int c = 0; c < 3; c++) m[7][c] = a[6 + c];
    m[7][3] = -(t[0] * a[6] + t[1] * a[7] + t[2] * a[8]);
    for (int r = 0; r < 2; r++) {
        float place = 0;
        for (int c = 0; c < 3; c++) {
            m[8 + r][c] = a[r * 3 + c];
            place -= t[c] * a[r * 3 + c];
        }
        m[8 + r][3] = place;
    }
    std::memcpy(m[10], now.vp, sizeof(now.vp));
    // the water drawn whole: its colour and how rough, the sky and the glint, the way to the sun in view space
    for (int c = 0; c < 4; c++) m[11][c] = p[20 + c], m[12][c] = p[24 + c];
    for (int c = 0; c < 3; c++) m[13][c] = p[28] * a[c] + p[29] * a[3 + c] + p[30] * a[6 + c];
    m[13][3] = p[31];  // how hard it rains
    std::memcpy(m[14], p + 32, sizeof(float) * 4 * 12);  // what fell in it
    mirror_ok_ = true;
    return true;
}

// The draw just made, again: the same geometry and vertex shader, the mirror's pixel shader blended over it by its
// alpha where the surface is the nearest thing (its own depth, drawn a moment ago, passes), writing no depth. A water
// drawn whole is the same draw: its alpha is 1 but far off and in the fog.
void D3D12Backend::DrawMirror(const Assembled& a, const PsoKey& k) {
    constexpr uint32_t kSrcAlpha = 0x302, kInvSrcAlpha = 0x303, kAdd = 0x8006;  // as the title's states hold them
    constexpr uint32_t kLessEqual = 0x203;
    constexpr uint32_t kColour = 7;  // red, green and blue: the target's alpha stays the surface's
    PsoKey mk;
    std::memcpy(&mk, &k, sizeof(mk));
    mk.ps = mirror_ph_;
    mk.blend = 1;
    mk.src = kSrcAlpha;
    mk.dst = kInvSrcAlpha;
    mk.op = kAdd;
    mk.wmask = k.wmask & kColour;
    mk.zwrite = 0;
    mk.zfunc = kLessEqual;
    DrawTextures from{};
    for (int i = 0; i < 4; i++) {
        from.sv[i].Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        from.sv[i].ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        from.sv[i].Format = kBgra;
        from.sv[i].Texture2D.MipLevels = 1;
        from.res[i] = nullptr;
    }
    // (not read: nothing behind the views, the shader loads none of them)
    if (mirror_read_) {
        from.res[0] = mirror_c_.Get();
        from.sv[0].Format = mirror_fmt_;
        from.res[1] = mirror_z_.Get();
    }
    from.sv[1].Format = kDepthRead;
    uint32_t views = EnsureViewSet(from);
    cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), views, srv_inc_));
    binds_.views = views;
    DrawAgain(a, mk);
}

// the draw just made, again with another pipeline; false while that is being built, or when it can't be made
bool D3D12Backend::DrawAgain(const Assembled& a, const PsoKey& k) {
    ID3D12PipelineState* pso = EnsurePipeline(k, false);
    if (!pso) return false;
    cl_->SetPipelineState(pso);
    binds_.pso = pso;
    if (a.index_count) {
        cl_->DrawIndexedInstanced(a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        cl_->DrawInstanced(a.draw_count, 1, 0, 0);
    }
    return true;
}

// The dome of the title's sky is being drawn into the frame's scene (stage 0's texture marked, bound_rt_ its target):
// whether it gets its second draw. The frame's first such draw says where the scene lies in the target (the title's
// Clouds call comes before the scene has set its viewport) and fills the constants.
bool D3D12Backend::SkyReady(const State& s) {
    SkyView& now = sky_v_;
    if (now.sent != presents_) return false;
    Target* rt = bound_rt_;
    if (!rt || rt->gw != guest_w_ || rt->gh != guest_h_) return false;
    if (!sky_ph_) {
        sky_ph_ = shaders_.Register(SkyHlsl(), "main", "ps_5_0");
        LOGR("d3d12: the sky's clouds are on, %ux%u", rt->w, rt->h);
    }
    if (!now.placed) {
        const Viewport& v = s.viewport;
        float sc = float(rt->w) / float(rt->gw);
        float x0 = std::clamp(std::floor(float(v.x) * sc), 0.0f, float(rt->w));
        float y0 = std::clamp(std::floor(float(v.y) * sc), 0.0f, float(rt->h));
        float x1 = std::clamp(std::floor(float(v.x + v.w) * sc), 0.0f, float(rt->w));
        float y1 = std::clamp(std::floor(float(v.y + v.h) * sc), 0.0f, float(rt->h));
        if (x1 <= x0 || y1 <= y0) return false;
        const float* p = now.p;
        float (*m)[4] = sky_;
        for (int i = 0; i < 4; i++) m[0][i] = p[i];
        m[1][0] = x0, m[1][1] = y0, m[1][2] = x1 - x0, m[1][3] = y1 - y0;
        std::memcpy(m[2], p + 4, sizeof(float) * 4 * 8);
        now.placed = true;
    }
    sky_drawn_ = presents_;
    return true;
}

// The dome's draw just made, again: the same geometry and vertex shader, the sky's pixel shader laid over it by
// (one, 1 - alpha), writing colour alone.
void D3D12Backend::DrawSky(const Assembled& a, const PsoKey& k) {
    constexpr uint32_t kOne = 1, kInvSrcAlpha = 0x303, kAdd = 0x8006;  // as the title's states hold them
    constexpr uint32_t kColour = 7;  // red, green and blue: the target's alpha stays the dome's
    PsoKey sk;
    std::memcpy(&sk, &k, sizeof(sk));
    sk.ps = sky_ph_;
    sk.blend = 1;
    sk.src = kOne;
    sk.dst = kInvSrcAlpha;
    sk.op = kAdd;
    sk.wmask = k.wmask & kColour;
    sk.zwrite = 0;
    // (no pipeline yet: this frame's sky is the title's own, whole)
    if (!DrawAgain(a, sk)) sky_drawn_ = UINT64_MAX;
}

// a single sample copy of t as it is now, made at t's size when there is none
bool D3D12Backend::MirrorCopy(Target& t, ComPtr<ID3D12Resource>& copy, D3D12_RESOURCE_STATES& state) {
    auto [src, st] = ReadableResource(t);
    if (!src) return false;
    if (!copy) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = src->GetDesc();
        td.Alignment = 0;
        if (!t.depth) td.Flags = D3D12_RESOURCE_FLAG_NONE;
        state = D3D12_RESOURCE_STATE_COPY_DEST;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, state, nullptr, IID_PPV_ARGS(&copy)))) {
            return false;
        }
    }
    Transition(src, *st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(copy.Get(), state, D3D12_RESOURCE_STATE_COPY_DEST);
    cl_->CopyResource(copy.Get(), src);
    Transition(copy.Get(), state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return true;
}

// The world's scene is done (s its targets): its colour and depth are kept for the next frame's mirroring draws, in a
// frame the title sent Reflections and while such draws were seen in the last half second of frames.
void D3D12Backend::MirrorKeep(const State& s) {
    constexpr uint64_t kIdle = 30;
    if (mirror_v_[0].sent != presents_ || mirror_failed_ || mirror_seen_ == UINT64_MAX || presents_ - mirror_seen_ > kIdle) return;
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    if (mirror_w_ != rt->w || mirror_h_ != rt->h || mirror_fmt_ != rt->fmt) {
        if (mirror_c_) Release(std::move(mirror_c_));
        if (mirror_z_) Release(std::move(mirror_z_));
        mirror_w_ = rt->w;
        mirror_h_ = rt->h;
        mirror_fmt_ = rt->fmt;
    }
    if (!MirrorCopy(*rt, mirror_c_, mirror_c_state_) || !MirrorCopy(*ds, mirror_z_, mirror_z_state_)) {
        mirror_failed_ = true;
        LOGE("d3d12: no copies of the frame for the reflections: surfaces are drawn without");
        return;
    }
    mirror_kept_ = presents_;
}

// multiplies occlusion from the scene's depth into its colour, p as d3d::Occlusion sends it. The frame's own scene
// only: views drawn to smaller targets are left
void D3D12Backend::Occlusion(const State& s, const float p[4 * kOcclusionRects]) {
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    const Viewport& v = s.viewport;
    float sc = float(rt->w) / float(rt->gw);
    D3D12_RECT rect;
    rect.left = std::clamp<LONG>(LONG(float(v.x) * sc), 0, LONG(rt->w));
    rect.top = std::clamp<LONG>(LONG(float(v.y) * sc), 0, LONG(rt->h));
    rect.right = std::clamp<LONG>(LONG(float(v.x + v.w) * sc), 0, LONG(rt->w));
    rect.bottom = std::clamp<LONG>(LONG(float(v.y + v.h) * sc), 0, LONG(rt->h));
    if (rect.right <= rect.left || rect.bottom <= rect.top || v.max_z <= v.min_z) return;
    if (!EnsureOcclusionTargets(rt->w, rt->h)) return;
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u occlusion rt %08X ds %08X\n", cap_.i++, s.rt.data, s.zs.data);
    }
    LOG_FIRST(1, "d3d12: ambient occlusion %s %ux%u, radius %.1f, projection %.4f %.4f, view z %.6f / (depth - %.8f)",
              p[6] == 2 ? "near" : p[6] ? "GTAO" : "SSAO", rt->w, rt->h, p[7], 1 / p[0], 1 / p[1], p[4], p[5]);
    // b1 of kAoHlsl: proj, zp with the viewport's depth range and the stored depth reversed, vp, opt (its step written per pass), fog, fog colour
    float zr = v.max_z - v.min_z;
    float w = float(rect.right - rect.left);
    float h = float(rect.bottom - rect.top);
    // (the title's depth is 1 - the stored one: taken from the constant here, where the small difference is kept)
    float past = float(1.0 - (double(v.min_z) + double(p[5]) * double(zr)));
    float c[kAoConstants] = {p[0], p[1], p[2], p[3], p[4] * zr, past, 0, 0,
                             float(rect.left), float(rect.top), w, h, p[7], kAoMaxSpan * h, 0, 0,
                             p[8], p[9], p[10], p[11] > 0 ? p[11] : 1.0f, p[12], p[13], p[14], 0};
    ID3D12Resource* depth = Feedback(*ds);  // a single sample copy to read
    if (!depth) return;
    // the shadow picture's depth, drawn this frame (d3d::SunShadows), and where this view lies in it
    // (d3d::SunOcclusion): the shade is lighter in the sun
    Target* sun = sun_view_on_ && sun_on_ && sun_begun_ && !sun_failed_ && !sun_shade_failed_ ? &sun_w_ : nullptr;
    sun_view_on_ = false;  // for this view only (the gun's scene is shaded after it)
    if (sun) {
        std::memcpy(c + 24, sun_view_, 12 * sizeof(float));
        c[36] = std::clamp(sun_view_[12], 0.0f, 1.0f);
        c[37] = sun_view_[13];
        c[39] = 1;
        Transition(sun->res.Get(), sun->state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
    AoPass raw{.entry = p[6] ? "gtao" : "occlusion", .rtv = OcclusionView(0), .depth = depth};
    if (p[6] == 2) {
        // what is held near the eye (d3d::OcclusionNear) has a first pass of its own
        raw.entry = "occlusion";
        if (!ao_near_failed_) {
            AoPass held = raw;
            held.entry = "occlusion_near";
            held.held = true;
            if (EnsureOcclusionPipeline(held)) {
                raw = held;
            } else {
                ao_near_failed_ = true;  // the plain pass from here on
                LOGE("d3d12: ambient occlusion's pass for the gun and hands was not made: they are shaded as the world is");
            }
        }
    }
    AoPass across{.entry = "occlusion_blur", .rtv = OcclusionView(1), .src = ao_[0].Get(), .step_x = 1};
    AoPass down{.entry = "occlusion_apply", .out = rt->fmt, .samples = rt->samples, .blend = true,
                .rtv = Cpu(rtv_heap_.Get(), rt->view, rtv_inc_), .src = ao_[1].Get(), .step_y = 1};
    if (sun) {
        AoPass lit = down;
        lit.entry = "occlusion_apply_sun";
        lit.depth = depth;
        lit.sun = sun->res.Get();
        lit.kept = SunKept();
        if (EnsureOcclusionPipeline(lit)) {
            down = lit;
        } else {
            sun_shade_failed_ = true;  // the plain pass from here on
            LOGE("d3d12: ambient occlusion cannot read the shadow picture's depth: it shades the same in sun and shade");
        }
    }
    bound_rt_ = bound_ds_ = nullptr;
    Transition(ao_[0].Get(), ao_state_[0], D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (!OcclusionPass(raw, c, rect, rt->w, rt->h)) return;
    Transition(ao_[0].Get(), ao_state_[0], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(ao_[1].Get(), ao_state_[1], D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (!OcclusionPass(across, c, rect, rt->w, rt->h)) return;
    Transition(ao_[1].Get(), ao_state_[1], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (OcclusionPass(down, c, rect, rt->w, rt->h)) {
        rt->drawn = true;
        ao_frame_ = presents_;
        ao_ds_ = ds;
        ao_draws_ = dof_draws_;
    }
}

// The clouds' shadows over the scene just drawn, and the sky's colour in its shade (d3d::CloudShade): one pass that
// multiplies the colour, from the scene's depth and, where the occlusion was laid just before, its picture. Only in a
// frame whose sky got the clouds: the shadows are those clouds'.
void D3D12Backend::CloudShade(const State& s, const float p[4 * kShadeRects]) {
    if (sky_drawn_ != presents_) return;
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    const Viewport& v = s.viewport;
    float sc = float(rt->w) / float(rt->gw);
    D3D12_RECT rect;
    rect.left = std::clamp<LONG>(LONG(float(v.x) * sc), 0, LONG(rt->w));
    rect.top = std::clamp<LONG>(LONG(float(v.y) * sc), 0, LONG(rt->h));
    rect.right = std::clamp<LONG>(LONG(float(v.x + v.w) * sc), 0, LONG(rt->w));
    rect.bottom = std::clamp<LONG>(LONG(float(v.y + v.h) * sc), 0, LONG(rt->h));
    if (rect.right <= rect.left || rect.bottom <= rect.top || v.max_z <= v.min_z) return;
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u cloud shade rt %08X ds %08X\n", cap_.i++, s.rt.data, s.zs.data);
    }
    // the occlusion was laid on this scene just before: its picture is this scene's and its copy of the depth holds
    bool after = ao_frame_ == presents_ && ao_ds_ == ds && ao_draws_ == dof_draws_;
    bool occluded = p[7] > 0.5f && after && ao_[1] && ao_w_ == rt->w && ao_h_ == rt->h;
    // b1 of CloudShadeHlsl: the depth as Occlusion gives it, the rest as sent
    float zr = v.max_z - v.min_z;
    float past = float(1.0 - (double(v.min_z) + double(p[5]) * double(zr)));
    float c[kAoConstants] = {p[0], p[1], p[2], p[3], p[4] * zr, past, p[20], p[21],
                             float(rect.left), float(rect.top), float(rect.right - rect.left), float(rect.bottom - rect.top),
                             p[6], occluded ? 1.0f : 0.0f, 0, 0,
                             p[8], p[9], p[10], p[22], p[12], p[13], p[14], p[23], p[16], p[17], p[18], p[11],
                             p[28], p[29], p[30], p[15], p[27], p[31], p[32], p[33],
                             p[24], p[25], p[26], p[19]};
    ID3D12Resource* depth = after && ds->fb ? ds->fb.Get() : Feedback(*ds);  // a single sample copy to read
    if (!depth) return;
    Transition(ds->fb.Get(), ds->fb_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    AoPass pass{.entry = "main", .out = rt->fmt, .samples = rt->samples, .blend = true, .shade = true,
                .rtv = Cpu(rtv_heap_.Get(), rt->view, rtv_inc_), .depth = depth,
                .src = occluded ? ao_[1].Get() : nullptr, .lut = ShadePattern()};
    bound_rt_ = bound_ds_ = nullptr;
    Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    bool drawn = OcclusionPass(pass, c, rect, rt->w, rt->h);
    if (drawn) rt->drawn = true;
    if (shade_said_ != (drawn ? 1 : 2)) {
        shade_said_ = drawn ? 1 : 2;
        if (drawn) {
            LOGR("d3d12: the clouds' shadows are on, %ux%u (the most %.2f, the sky's colour %.2f %.2f %.2f)", rt->w, rt->h,
                 p[11], p[24], p[25], p[26]);
        } else {
            LOGE("d3d12: the clouds' shadows could not be drawn: their shader was not made");
        }
    }
}

// The pattern's picture once it is made; until then, and if it cannot be made, none: the pass works the pattern out
// for every pixel as before.
ID3D12Resource* D3D12Backend::ShadePattern() {
    if (shade_lut_state_ == 0) {
        shade_bake_ = std::async(std::launch::async, BakeCloudShade);
        shade_lut_state_ = 1;
    }
    if (shade_lut_state_ == 1 && shade_bake_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        std::vector<uint8_t> data = shade_bake_.get();
        constexpr uint32_t kRow = kCloudBakeSize * 2;
        if (data.size() == size_t(kRow) * kCloudBakeSize) {
            shade_lut_ = MakePicture(kCloudBakeSize, kCloudBakeSize, DXGI_FORMAT_R8G8_UNORM, data.data(), kRow);
        }
        if (shade_lut_) {
            shade_lut_state_ = 2;
            LOGR("d3d12: the clouds' shadow pattern is read from a picture made once, %ux%u", kCloudBakeSize, kCloudBakeSize);
        } else {
            shade_lut_state_ = 3;
            LOGE("d3d12: no picture for the clouds' shadow pattern: it is worked out for every pixel");
        }
    }
    if (!shade_lut_) return nullptr;
    Pic& p = static_cast<Pic&>(*shade_lut_);
    Transition(p.res, *p.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return p.res;
}

bool D3D12Backend::EnsureOcclusionTargets(uint32_t w, uint32_t h) {
    if (ao_[kAoTargets - 1] && ao_w_ == w && ao_h_ == h) return true;
    ao_w_ = ao_h_ = 0;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(kAoFormat, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    for (int i = 0; i < kAoTargets; i++) {
        if (ao_[i]) Release(std::move(ao_[i]));
        ao_state_[i] = D3D12_RESOURCE_STATE_RENDER_TARGET;
        HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, ao_state_[i], nullptr,
                                                   IID_PPV_ARGS(&ao_[i]));
        if (FAILED(hr)) {
            LOGE("d3d12: no %ux%u ambient occlusion target", w, h);
            return false;
        }
        dev_->CreateRenderTargetView(ao_[i].Get(), nullptr, OcclusionView(i));
    }
    ao_w_ = w;
    ao_h_ = h;
    return true;
}

ID3D12PipelineState* D3D12Backend::EnsureOcclusionPipeline(const AoPass& a) {
    uint64_t bits = uint64_t(a.out) | uint64_t(a.blend) << 32 | uint64_t(a.samples) << 40 | uint64_t(a.shade) << 48 |
                    uint64_t(a.lut != nullptr) << 49;
    uint64_t key = Hash(a.entry, std::strlen(a.entry), Hash(kAoHlsl, std::strlen(kAoHlsl), bits));
    auto& pso = blit_psos_[key];
    if (pso) return pso.Get();
    uint64_t vh, ph;
    ID3DBlob* vs = Compile(kAoHlsl, "vs", "vs_5_0", vh);
    ID3DBlob* ps = a.shade  ? Compile(CloudShadeHlsl(a.lut != nullptr), a.entry, "ps_5_0", ph)
                   : a.held ? Compile(AoNearHlsl(), a.entry, "ps_5_0", ph)
                            : Compile(AoHlsl(a.sun != nullptr, true), a.entry, "ps_5_0", ph);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, a.out, a.samples);
    if (a.blend) {
        // dst = dst * src.a + src; the alpha the title's blends read stays
        auto& b = d.BlendState.RenderTarget[0];
        b.BlendEnable = TRUE;
        b.SrcBlend = D3D12_BLEND_ONE;
        b.SrcBlendAlpha = D3D12_BLEND_ZERO;
        b.DestBlend = D3D12_BLEND_SRC_ALPHA;
        b.DestBlendAlpha = D3D12_BLEND_ONE;
        b.BlendOp = D3D12_BLEND_OP_ADD;
        b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        if (a.shade) {
            // dst = dst * src * 2: a half leaves the colour as it is, more lights it
            b.SrcBlend = D3D12_BLEND_DEST_COLOR;
            b.DestBlend = D3D12_BLEND_SRC_COLOR;
        }
    }
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso.Get();
}

// t0 the scene's depth, t1 the pass before
bool D3D12Backend::OcclusionPass(const AoPass& a, float c[kAoConstants], const D3D12_RECT& rect, uint32_t w,
                                 uint32_t h) {
    ID3D12PipelineState* pso = EnsureOcclusionPipeline(a);
    if (!pso) return false;
    uint32_t slot = AllocSrvSlots(4);
    ID3D12Resource* res[4] = {a.depth, a.src, a.sun, a.lut ? a.lut : a.kept};
    const DXGI_FORMAT fmt[4] = {kDepthRead, kAoFormat, kSunDepthRead, a.lut ? DXGI_FORMAT_R8G8_UNORM : kSunDepthRead};
    for (int i = 0; i < 4; i++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = res[i] ? fmt[i] : kBgra;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(res[i], &sv, Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    c[kAoStepX] = a.step_x;
    c[kAoStepY] = a.step_y;
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, c, kAoConstants * sizeof(float));
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    cl_->OMSetRenderTargets(1, &a.rtv, FALSE, nullptr);
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &rect);
    DrawFullScreen(pso, cb.gpu, slot);
    bound_rt_ = bound_ds_ = nullptr;
    return true;
}

// A title that draws the world, clears depth alone, draws the gun and clears depth again (g_dof's): the clear that
// ends the gun's scene is where the frame goes out of focus, the gun's depth still there and the HUD not yet drawn.
void D3D12Backend::DepthOfFieldStep(const State& s, uint32_t flags) {
    constexpr uint32_t kWorldDraws = 25;  // fewer is not the world's scene
    if ((flags & kClearTarget) || !(flags & kClearZ) || !s.zs.data) return;
    uint32_t draws = dof_draws_;
    dof_draws_ = 0;
    if (dof_stage_ == 0) {
        if (draws >= kWorldDraws) {
            dof_stage_ = 1;
            MirrorKeep(s);
        }
        return;
    }
    if (dof_stage_ != 1) return;
    dof_stage_ = 2;
    if (draws) {
        // the gun by its own depth first, then the frame around the sight picture
        float gun = std::clamp(g_gun_blur.load(std::memory_order_relaxed), 0.0f, 1.0f);
        float around = std::clamp(g_dof.load(std::memory_order_relaxed), 0.0f, 1.0f);
        if (gun > 0.01f) GunBlur(s, gun);
        if (around > 0.01f) DepthOfField(s, around);
    }
}

void D3D12Backend::GunBlur(const State& s, float amount) {
    constexpr float kRadius = 0.011f;            // the widest blur, of the frame's height
    constexpr float kNear = 8.0f, kFar = 30.0f;  // near planes away: all of the blur, and none
    // a title's own end for the gun in hand (g_gun_reach), the start kept in proportion: one steady distance for a
    // gun, where reading the end off the picture made the blur jump as the gun kicked
    float end = g_gun_reach.load(std::memory_order_relaxed);
    end = end > 0 && std::isfinite(end) ? std::clamp(end, 2.0f, 400.0f) : kFar;
    float start = kNear * end / kFar;
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = EnsureTarget(s.zs, true);
    if (!rt || !ds || rt->w != ds->w || rt->h != ds->h) return;
    Picture* colour = CopyTarget(*rt);
    Picture* depth = CopyTarget(*ds);
    if (!colour || !depth) return;
    float clear = g_gun_clear.load(std::memory_order_relaxed);
    clear = clear > 0 && std::isfinite(clear) ? std::min(clear, 2.0f) : 0.0f;
    const float p[8] = {1.0f / float(rt->w), 1.0f / float(rt->h), amount, float(rt->h) * kRadius, start, end,
                        float(rt->w) / float(rt->h), clear};
    RunPass({.hlsl = kGunBlurHlsl, .ps = "gun_blur", .in = {colour, depth}, .constants = p, .bytes = sizeof(p)}, *rt);
}

void D3D12Backend::DepthOfField(const State& s, float amount) {
    constexpr float kRadius = 0.014f;              // the widest blur, of the frame's height
    constexpr float kSharp = 0.30f, kWhole = 0.95f;  // half heights from the middle: sharp inside, all of the blur outside
    Target* rt = EnsureTarget(s.rt, false);
    if (!rt) return;
    Picture* colour = CopyTarget(*rt);
    if (!colour) return;
    // the frame is shown as a picture of this shape whatever the target's own
    float aspect = g_shown_aspect;
    const float p[8] = {1.0f / float(rt->w), 1.0f / float(rt->h), amount, float(rt->h) * kRadius, aspect, kSharp, kWhole};
    RunPass({.hlsl = kDofHlsl, .ps = "dof", .in = {colour}, .constants = p, .bytes = sizeof(p)}, *rt);
}

// SMAA's three passes: the preset, the reference shader, the passes' entry points
const std::string& SmaaHlsl() {
    static const std::string hlsl = std::string(kSmaaConfig) + kSmaaHlsl + kSmaaPasses;
    return hlsl;
}

// gpu::SaveFrame: the frame about to be presented, filtered to the asked width, its rows cut out and made opaque
void D3D12Backend::SaveFrame(const Surface& front, const FrameSave& save) {
    Target* t = FindTarget(front, false);
    FrameSaveSize size = SaveSize(save);
    std::vector<uint8_t> px;
    Readable r = t ? ReadableResource(*t) : Readable{};
    ComPtr<ID3D12Resource> down = r.res ? Shrink(r.res, *r.state, t->fmt, size.w, size.h, {.mul = t->range}) : nullptr;
    if (!down || !ReadBack(down.Get(), size.w, size.h, px)) {
        LOGW("d3d12: no picture of the frame for %s", save.path.filename().string().c_str());
        return;
    }
    WriteFrameSave(save, px, "d3d12");
}

// gpu::g_screenshot: back, the back buffer as it is about to be shown. With HDR output that holds HDR10, so the picture
// is put together from what DrawHdr10Frame made it of, the frame and the panel over it
void D3D12Backend::SaveScreenshot(ID3D12Resource* back) {
    std::vector<uint8_t> px;
    std::vector<uint8_t> panel;
    bool read = false;
    if (hdr_out_ && out_[1]) {
        for (int i = 0; i < 2; i++) Transition(out_[i].Get(), out_state_[i], D3D12_RESOURCE_STATE_COPY_SOURCE);
        read = ReadBack(out_[0].Get(), bb_w_, bb_h_, px) && ReadBack(out_[1].Get(), bb_w_, bb_h_, panel);
        // the panel's colour is multiplied by its alpha already
        for (size_t i = 0; read && i < px.size(); i++) {
            uint32_t rest = 255 - panel[i | 3];
            px[i] = uint8_t(std::min<uint32_t>(panel[i] + (px[i] * rest + 127) / 255, 255));
        }
    } else {
        read = ReadBack(back, bb_w_, bb_h_, px);
    }
    if (!read) {
        LOGW("d3d12: no picture of the window for a screenshot");
        return;
    }
    SaveWindowPicture(px, bb_w_, bb_h_);
}

// SMAA's blend of the frame about to be shown, in edges, blend weights and the blend itself; the frame as it is while
// the setting is off, the title holds it off, or it can't run
Pic* D3D12Backend::Smaa(Pic* shown) {
    if (!shown || !app::Get().smaa || g_smaa_off.load(std::memory_order_relaxed)) return shown;
    // smaa_textures.h: area 160 x 560 in two channels, search 64 x 16 in one
    constexpr uint32_t kAreaW = 160, kAreaH = 560, kSearchW = 64, kSearchH = 16;
    static_assert(sizeof(kSmaaArea) == kAreaW * kAreaH * 2 && sizeof(kSmaaSearch) == kSearchW * kSearchH);
    if (!smaa_lut_[0]) smaa_lut_[0] = MakePicture(kAreaW, kAreaH, DXGI_FORMAT_R8G8_UNORM, kSmaaArea, kAreaW * 2);
    if (!smaa_lut_[1]) smaa_lut_[1] = MakePicture(kSearchW, kSearchH, DXGI_FORMAT_R8_UNORM, kSmaaSearch, kSearchW);
    const DXGI_FORMAT fmt[kSmaaTargets] = {DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, shown->fmt};
    for (int i = 0; i < kSmaaTargets; i++) {
        Picture*& p = smaa_[i];
        if (p && p->w == shown->w && p->h == shown->h && p->fmt == fmt[i]) continue;
        if (p) ReleasePicture(p);
        p = MakePicture(shown->w, shown->h, fmt[i], nullptr, 0);
        if (p && i == kSmaaTargets - 1) LOGR("d3d12: SMAA on, %ux%u", shown->w, shown->h);
    }
    bool ok = smaa_lut_[0] && smaa_lut_[1] && smaa_[0] && smaa_[1] && smaa_[2];
    const float p[8] = {1.0f / float(shown->w), 1.0f / float(shown->h), float(shown->w), float(shown->h)};
    const char* hlsl = SmaaHlsl().c_str();
    // the first two passes leave out the pixels they have nothing for, so their pictures start each frame clear
    for (int i = 0; ok && i < 2; i++) FillPicture(static_cast<Pic&>(*smaa_[i]), nullptr, 0);
    ok = ok && RunPass({.hlsl = hlsl, .vs = "vs_edges", .ps = "smaa_edges", .in = {shown}, .constants = p, .bytes = sizeof(p)}, *smaa_[0]) &&
         RunPass({.hlsl = hlsl, .vs = "vs_weights", .ps = "smaa_weights", .in = {smaa_[0], smaa_lut_[0], smaa_lut_[1]}, .constants = p, .bytes = sizeof(p)}, *smaa_[1]) &&
         RunPass({.hlsl = hlsl, .vs = "vs_blend", .ps = "smaa_blend", .in = {shown, smaa_[1]}, .constants = p, .bytes = sizeof(p)}, *smaa_[2]);
    if (ok) return static_cast<Pic*>(smaa_[2]);
    static bool told = false;
    if (!told) LOGR("d3d12: SMAA is on but could not run: the frame is shown without it");
    told = true;
    return shown;
}

// a new pack setting, new pictures from the title or a new output size: every texture lets go of its old copy and looks
// again before it draws
void D3D12Backend::LatchOverrides(float scale) {
    uint32_t dump_gen = texturedumper::Generation();
    uint32_t override_ver = texture_override::Version();
    bool pictures = override_ver != override_ver_ || scale != override_scale_;
    if (dump_gen == dump_gen_ && !pictures) return;
    if (pictures) {
        for (auto& entry : override_textures_) Release(std::move(entry.second.second.res));
        override_textures_.clear();
    }
    dump_gen_ = dump_gen;
    override_ver_ = override_ver;
    override_scale_ = scale;
    latch_gen_++;
}

// HoldFrame: the frame buffer last shown while the title's next one has nothing drawn in it. A hold lasts until a frame
// draws again, ten seconds at most
Target* D3D12Backend::HeldFrame() {
    constexpr uint64_t kHoldPresents = 600;
    bool start = hold_pending_;
    hold_pending_ = false;
    if (start) {
        hold_ = true;
        hold_from_ = presents_;
    } else if (hold_ && (drew_ || presents_ - hold_from_ > kHoldPresents)) {
        hold_ = false;
    }
    if (!hold_ || drew_ || !shown_) return nullptr;
    for (auto& [key, t] : targets_) {
        if (!t.depth && t.data == shown_) return &t;
    }
    return nullptr;
}

// the frame is done: what it said of its effects goes
void D3D12Backend::EndEffects() {
    drew_ = false;
    // the title asks for the picture's depth each frame. It works once a picture was cleared or drawn with its depth,
    // and from then on (a frame without a picture, a pause, does not take it back) unless something failed
    if (sun_on_ && sun_drawn_ && !sun_failed_ && !sun_works_) {
        sun_works_ = true;
        LOGR("d3d12: shadows from the picture's depth");
    }
    g_sun_depth_ok.store(sun_works_ && !sun_failed_, std::memory_order_relaxed);
    sun_on_ = sun_drawn_ = sun_view_on_ = sun_begun_ = false;
    dof_draws_ = 0;
    dof_stage_ = 0;
}
