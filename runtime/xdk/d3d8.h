#pragma once
#include <mutex>

#include "gpu/backend.h"
#include "gpu/state.h"

namespace d3d {

gpu::State& State();
std::recursive_mutex& Lock();
// the title's thread: presents show the last picture drawn until the title draws again (gpu::Backend::HoldFrame)
void HoldFrame();
// the title's thread, between its draws: darkens the corners and creases of what the render target holds now, from
// the depth drawn so far (a title calls it once its solid world is drawn and before smoke, glass and the like).
// m: the scene's camera to screen matrix, row vectors, as SetTransform takes one; gtao: GTAO, else SSAO;
// radius: how far a surface is shaded from, in the title's world units; strength: 1 as worked out, 2 twice as dark;
// fog: the fog already in the picture over view depth, min(saturate(fog[0] * z + fog[1]), fog[2]), and its colour
// (red, green, blue, 0 to 1): what the fog covers is not darkened. Null for no fog
void Occlusion(const float* m, bool gtao, float radius, float strength, const float* fog, const float* fog_colour);
// The same for a scene of what is held near the eye, alone in its depth (a gun and the hands on it): shade that needs
// no surface normal, so a model of a few flat sides is shaded smoothly, and that reaches wider over the view.
void OcclusionNear(const float* m, float radius, float strength);
// the title's thread, before this frame's shadow picture (the target of g_boost_size) is drawn: everything drawn into
// it keeps its depth along the picture's camera, and where the world lays the picture on itself it compares that depth
// instead of reading the picture's alpha, so the picture can hold the ground and what stands on it. From the stage's
// coordinates (u, v, s) over their w: depth = from . (u, v, s, 1), 0 at the picture's near plane and 1 at its far one,
// as the picture's own draws store it. gain: the shadow handed to the title's combiners in place of the alpha is
// times this; shade: where the stage before the picture's holds baked light, the shadow darkens it only to this level
// (0: not); bias: a receiver is lit up to this much depth behind what the picture holds; slope: the most depth per
// unit of u or v a receiver's plane is taken to have. gpu::g_sun_depth_ok says when it works.
//
// The picture's depth is a target of the renderer's own, and what is drawn into the picture is drawn into that only,
// with no colour. A title whose picture holds much that does not move (a level's meshes) need not draw that every
// frame, while the picture's camera stays where it is: SunPicture::keep says what this frame's draws into it are.
//   kSunWhole   all of it, as a title that keeps nothing draws it
//   kSunStill   only what does not move, or a share of it: added to the part the renderer is making under the
//               number id (begun empty when the number is new). This frame's world still reads the picture as the
//               frame before left it, whose camera may have been another: across, up and from give that picture's
//               u, v and depth from this frame's stage coordinates
//   kSunMoving  only what moves, drawn over a copy of the part number id: the one kept so far, or the one being
//               made, which then is the kept one. Where the renderer holds neither under that number
//               (gpu::g_sun_static_lost counts up) the frame's picture has what moves alone
// In kSunWhole and kSunMoving across and up are {1, 0, 0, 0} and {0, 1, 0, 0}: the stage's own u and v.
// fade: the picture's shadows end, fading over a twentieth of it, fade[2] inside the square that lies fade[0], fade[1]
// from the picture's own in u and v: a kept picture's camera lags the place the title would put it, and the square
// the shadows end at need not jump with it.
using gpu::SunKeep, gpu::kSunWhole, gpu::kSunMoving, gpu::kSunStill;
struct SunPicture {
    float across[4] = {1, 0, 0, 0}, up[4] = {0, 1, 0, 0}, from[4] = {};
    float gain = 1, shade = 0, bias = 0, slope = 0;
    float fade[3] = {};
    SunKeep keep = kSunWhole;
    int id = 0;
};
void SunShadows(const SunPicture& p);
// the title's thread, after SunShadows and before this frame's Occlusion: where the scene's view space lies in the
// shadow picture, three rows of four taking (x, y, z, 1) of view space to the picture's u, v and depth (as
// SunShadows' from gives it). In the sun the shade takes away only keep of what it does out of it (the ambient light it
// darkens is a small part of a sunlit surface's), so it matches the shadows the sun casts. bias: the depth a point
// may lie behind what the picture holds and still be lit.
void SunOcclusion(const float view_to_sun[12], float keep, float bias);

// the title's thread, once a frame before the scene's world is drawn: surfaces drawn after it with a texture the
// title marked as mirroring on stage 0 (gpu::texture_override::kMirror; level ones, still water) are drawn a second
// time with what the last frame's picture held along each pixel's mirrored line of sight, rippled. Nothing else of
// the surface's draw changes, and a surface drawn blended is left as it is.
// m: the scene's camera to screen matrix, as Occlusion takes it; view: the world to camera matrix, 16 floats, row
// vectors (a rotation and a place, the world's up its third row); strength: 1 as worked out, less for less of the
// mirror; seconds: a clock for the ripples, counted round 64.
// The first frame, and one whose view the last frame's picture cannot serve, is drawn without.
// water: those surfaces are water drawn whole instead. The second draw covers the title's own with a water of the
// renderer's: waves that move, its own colour darker where it is looked down into, the mirror, the sky's colour where
// the picture has nothing to mirror, and the sun's glint. Far off (from 5000 units, all of it at 14000) and in the
// fog the title's surface is left to show. A frame without the last one's picture is drawn with the sky's colour.
constexpr int kWaterSplashes = 12;
struct Water {
    float tone[3];   // the water's own colour: what the title's picture of it averages
    float rough;     // how rough: 1 a sea, less for stiller water (above 0)
    float sky[3];    // the sky's colour
    float glint;     // how bright the sun glints in it, 0 for none
    float sun[3];    // the way to the sun in the world, a unit vector
    float rain;      // how hard it rains on it, 0 for none to 1: rings where the drops land
    // What fell in it of late. The water is pushed down there, waves run out, it is churned white and the spray
    // speckles it as it falls back: how wide and for how long by the kind. x, y and z in the world (drawn on a water
    // within 40 units of that height); w 0 for none, else the seconds since it fell (under 16) + 16 times its kind:
    // 1 a rifle's round, 2 a heavy machine gun's, 3 a cannon's, 4 a small thing fallen in, 5 a large one, 6 a
    // grenade, 7 a tank's shell, 8 an artillery shell or a bomb.
    float splash[kWaterSplashes][4];
};
void Reflections(const float* m, const float* view, float strength, float seconds, const Water* water = nullptr);

// the title's thread, once a frame before its sky's scene is drawn: the sky gets clouds of the renderer's. A draw
// after it with a texture the title marked as the sky's dome on stage 0 (gpu::texture_override::kSky) is drawn a
// second time over itself: two sheets of cloud that drift, lit from the sun's side, the sun's glow and the sun; by
// night stars, and the moon's glow through the cloud gathered over it. The draws of that frame with a texture marked
// as a layer the clouds stand in for (kSkyLayer: the title's painted clouds, its picture of the sun's glow, its
// moon) are left out. Everything else of the title's sky is drawn as it was.
// m: the sky scene's camera to screen matrix, as Occlusion takes it; view: its world to camera matrix, as
// Reflections takes it (the world's up its third row).
struct Sky {
    float sun[3];     // the way to the sun, by night the moon, in the world: a unit vector, all 0 for none
    float reach;      // how wide the glow lies round it: the tangent of the angle it ends at
    float glow[3];    // the glow's colour
    float glow_most;  // how much of the dome the glow hides at its middle, 0 to 1
    float dark[3];    // the clouds' colour in their own shade
    float cover;      // how much cloud: what the cloud's edge is cut at, about 0.40 for a heavy sky to 0.52 for a light one
    float mid[3];     // the clouds' colour
    float night;      // 0 by day to 1 by night
    float light[3];   // the clouds' colour where the sun or the moon lights them
    float seconds;    // a clock for the clouds' drift, counted round 16384
    float wind[2];    // how far the clouds drift a second along the world's x and y, in heights of the cloud
};
void Clouds(const float* m, const float* view, const Sky& sky);

// The shadows of those clouds on the scene just drawn, and the sky's colour in its shade: one pass over the scene
// from its depth, to be called when its solid things are drawn and its see-through ones are not yet, after Occlusion
// where that is called. m, view: as Clouds takes them, this scene's. Drawn only in a frame whose sky got the clouds.
struct Shade {
    float clouds;     // the most the clouds' shadows darken, 0 for none
    float size;       // the size of the shadows' sheet in the world: about the width of one cloud's shadow
    float cover;      // Sky::cover
    float soft;       // how wide a shadow's edge is: about 0.05 crisp to 0.3 soft
    float drift[2];   // how far the sheet has drifted, in its sizes
    float sun[3];     // Sky::sun: the shadows fall along it
    float tint[3];    // the colour shade takes: the sky's with its brightness taken out, about 1 each
    float tint_most;  // how much of it a full shade takes, 0 for none
    float fog[3];     // as Occlusion's: fogged pixels are left as they are
    bool occlusion;   // Occlusion was called for this scene just before: its shade takes the colour too
    bool at_eye;      // the scene is the gun's: all of it is shaded as the place the eye stands at
};
void CloudShade(const float* m, const float* view, const Shade& shade);
// n values for the render hooks' Command, reached in order with the draws made before and after
void Post(uint32_t id, const float* p = nullptr, uint32_t n = 0);

}  // namespace d3d
