import{c as U,a as G,b as k,w as B,d as $,i as K}from"./core-BJ5RpFzP.js";(function(){const e=document.createElement("link").relList;if(e&&e.supports&&e.supports("modulepreload"))return;for(const i of document.querySelectorAll('link[rel="modulepreload"]'))s(i);new MutationObserver(i=>{for(const n of i)if(n.type==="childList")for(const a of n.addedNodes)a.tagName==="LINK"&&a.rel==="modulepreload"&&s(a)}).observe(document,{childList:!0,subtree:!0});function t(i){const n={};return i.integrity&&(n.integrity=i.integrity),i.referrerPolicy&&(n.referrerPolicy=i.referrerPolicy),i.crossOrigin==="use-credentials"?n.credentials="include":i.crossOrigin==="anonymous"?n.credentials="omit":n.credentials="same-origin",n}function s(i){if(i.ep)return;i.ep=!0;const n=t(i);fetch(i.href,n)}})();class Q{_running=!1;_frame=0;_elapsed=0;_lastTime=0;_rafId=0;_targetFrameMs=1e3/60;_frameTimes=[];_ftLen=60;_callback;constructor(e){this._callback=e}start(){this._running||(this._running=!0,this._lastTime=performance.now(),this._tick())}stop(){this._running=!1,cancelAnimationFrame(this._rafId)}get fps(){if(this._frameTimes.length<2)return 0;const e=this._frameTimes.reduce((t,s)=>t+s,0)/this._frameTimes.length;return e>0?1e3/e:0}get frame(){return this._frame}get elapsed(){return this._elapsed}_tick=()=>{if(!this._running)return;this._rafId=requestAnimationFrame(this._tick);const e=performance.now(),t=e-this._lastTime;if(t<this._targetFrameMs*.85)return;this._lastTime=e;const s=Math.min(t,50);this._frameTimes.push(t),this._frameTimes.length>this._ftLen&&this._frameTimes.shift(),this._elapsed+=s,this._callback(s/1e3,this._elapsed/1e3,this._frame++)}}const J=`// ─────────────────────────────────────────────────────────────────────────────
// Tiled O(N²) N-Body Force Compute Shader
//
// Arithmetic intensity analysis:
//   Naive O(N²): 1.25 FLOP/byte  → memory-bound → ~3% GPU utilization
//   Tiled (T=64): ~80 FLOP/byte  → compute-bound → ~100% GPU utilization
//
// Each workgroup cooperatively loads a TILE of particles into shared memory.
// All 64 threads then compute forces against the entire tile from fast SRAM,
// reducing global memory reads by 64×.
// ─────────────────────────────────────────────────────────────────────────────

struct SimParams {
  N:            u32,   // total particle count
  G:            f32,   // gravitational constant
  softening_sq: f32,   // softening length²  (prevents singularities)
  _pad:         f32,
}

@group(0) @binding(0) var<uniform>            params:    SimParams;
@group(0) @binding(1) var<storage, read>      positions: array<vec4f>; // xyz=pos, w=mass
@group(0) @binding(2) var<storage, read_write> forces:   array<vec4f>; // xyz=acc, w=unused

// Shared memory tile — 64 × 16 bytes = 1 KB per workgroup
const TILE: u32 = 64u;
var<workgroup> tile: array<vec4f, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id)  lid: vec3u,
) {
  let i         = gid.x;
  let in_bounds = i < params.N;

  // Out-of-bounds threads must NOT exit early — workgroupBarrier() requires
  // uniform control flow. Use select to safely load a zero sentinel instead.
  let pi = select(vec4f(0.0), positions[i], in_bounds);
  var acc = vec3f(0.0);

  let num_tiles = (params.N + TILE - 1u) / TILE;

  for (var t = 0u; t < num_tiles; t++) {
    // ── Cooperative tile load (one coalesced 128-bit read per thread) ──
    let j = t * TILE + lid.x;
    tile[lid.x] = select(vec4f(0.0), positions[j], j < params.N);
    workgroupBarrier();  // all threads reach this — uniform control flow ✓

    // ── Inner loop: ALL reads from fast shared memory (high reuse) ──
    for (var k = 0u; k < TILE; k++) {
      let pj  = tile[k];
      let r   = pj.xyz - pi.xyz;
      let d2  = dot(r, r) + params.softening_sq;
      // inverseSqrt maps to hardware RSQRT — fastest path on Apple GPU
      let inv = inverseSqrt(d2);
      let f   = params.G * pj.w * (inv * inv * inv);  // G*mj / r³
      acc += r * f;
    }
    workgroupBarrier();  // all threads reach this — uniform control flow ✓
  }

  // Only write valid lanes — no early return needed
  if (in_bounds) {
    forces[i] = vec4f(acc, 0.0);
  }
}
`,Z=`// ─────────────────────────────────────────────────────────────────────────────
// Integration Shader — Drift and Kick for Yoshida / Leapfrog
//
// Both operations share the same formula:  dst[i].xyz += src[i].xyz * scale
//
//   DRIFT:  src = velocities,  dst = positions   (scale = c_i * dt)
//   KICK:   src = forces,      dst = velocities  (scale = d_i * dt)
//
// Different bind groups select which buffers play src / dst.
// The .w component (mass / padding) is always preserved unchanged.
// ─────────────────────────────────────────────────────────────────────────────

struct IntegParams {
  N:     u32,
  scale: f32,  // coeff * dt  (may be negative for Yoshida middle steps)
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<uniform>             params: IntegParams;
@group(0) @binding(1) var<storage, read>       src:    array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst:    array<vec4f>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.N) { return; }
  let d = dst[i];
  let s = src[i];
  dst[i] = vec4f(d.xyz + s.xyz * params.scale, d.w);
}
`,N=Math.cbrt(2),O=1/(2-N),D=-N/(2-N),q=[O/2,(D+O)/2,(D+O)/2,O/2],j=[O,D,O];class ee{device;params;buffers;simParamsBuf;forcePipeline;integPipeline;forceBindGroup;driftBindGroups=[];kickBindGroups=[];driftBufs=[];kickBufs=[];querySet=null;timestampBuf=null;readbackBuf=null;hasTimestamps;lastGpuMs=0;constructor(e,t,s){this.device=e,this.params={...t},this.hasTimestamps=s,this._init()}_init(){const{device:e,params:t}=this,s=t.N,i=s*4*Float32Array.BYTES_PER_ELEMENT;this.buffers={positions:U(e,i,"positions"),velocities:U(e,i,"velocities"),forces:U(e,i,"forces")},this.simParamsBuf=G(e,16,"simParams"),this._writeSimParams();const n=k(e,J,"force_tiled"),a=k(e,Z,"integrate"),r=e.createBindGroupLayout({label:"force_bgl",entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},{binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]});this.forcePipeline=e.createComputePipeline({label:"force",layout:e.createPipelineLayout({bindGroupLayouts:[r]}),compute:{module:n,entryPoint:"main"}}),this.forceBindGroup=e.createBindGroup({label:"force_bg",layout:r,entries:[{binding:0,resource:{buffer:this.simParamsBuf}},{binding:1,resource:{buffer:this.buffers.positions}},{binding:2,resource:{buffer:this.buffers.forces}}]});const l=e.createBindGroupLayout({label:"integ_bgl",entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},{binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]});this.integPipeline=e.createComputePipeline({label:"integrate",layout:e.createPipelineLayout({bindGroupLayouts:[l]}),compute:{module:a,entryPoint:"main"}}),this.driftBufs=q.map((c,h)=>{const u=G(e,16,`drift_${h}`);return B(e,u,new Float32Array([s,c*t.dt,0,0])),u}),this.kickBufs=j.map((c,h)=>{const u=G(e,16,`kick_${h}`);return B(e,u,new Float32Array([s,c*t.dt,0,0])),u}),this.driftBufs.push((()=>{const c=G(e,16,"leapfrog_drift");return B(e,c,new Float32Array([s,.5*t.dt,0,0])),c})()),this.kickBufs.push((()=>{const c=G(e,16,"leapfrog_kick");return B(e,c,new Float32Array([s,t.dt,0,0])),c})()),this.driftBindGroups=this.driftBufs.map(c=>e.createBindGroup({layout:l,entries:[{binding:0,resource:{buffer:c}},{binding:1,resource:{buffer:this.buffers.velocities}},{binding:2,resource:{buffer:this.buffers.positions}}]})),this.kickBindGroups=this.kickBufs.map(c=>e.createBindGroup({layout:l,entries:[{binding:0,resource:{buffer:c}},{binding:1,resource:{buffer:this.buffers.forces}},{binding:2,resource:{buffer:this.buffers.velocities}}]})),this.hasTimestamps&&(this.querySet=e.createQuerySet({type:"timestamp",count:2}),this.timestampBuf=e.createBuffer({size:16,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC}),this.readbackBuf=$(e,16,"ts_readback"))}_writeSimParams(){const{N:e,G:t,softening:s}=this.params;B(this.device,this.simParamsBuf,new Float32Array([e,t,s*s,0]))}updateParams(e){if(Object.assign(this.params,e),this._writeSimParams(),e.dt!==void 0){const{N:t,dt:s}=this.params;q.forEach((i,n)=>B(this.device,this.driftBufs[n],new Float32Array([t,i*s,0,0]))),j.forEach((i,n)=>B(this.device,this.kickBufs[n],new Float32Array([t,i*s,0,0]))),B(this.device,this.driftBufs[4],new Float32Array([t,.5*s,0,0])),B(this.device,this.kickBufs[3],new Float32Array([t,s,0,0]))}}upload(e,t){B(this.device,this.buffers.positions,e),B(this.device,this.buffers.velocities,t)}encodeStep(e){const t=this.params.N,s=Math.ceil(t/64),i=Math.ceil(t/256);this.params.useYoshida?this._encodeYoshida(e,s,i):this._encodeLeapfrog(e,s,i)}_dispatchForce(e,t){e.setPipeline(this.forcePipeline),e.setBindGroup(0,this.forceBindGroup),e.dispatchWorkgroups(t)}_dispatchDrift(e,t,s){e.setPipeline(this.integPipeline),e.setBindGroup(0,this.driftBindGroups[t]),e.dispatchWorkgroups(s)}_dispatchKick(e,t,s){e.setPipeline(this.integPipeline),e.setBindGroup(0,this.kickBindGroups[t]),e.dispatchWorkgroups(s)}_encodeYoshida(e,t,s){const i={};this.hasTimestamps&&this.querySet&&(i.timestampWrites={querySet:this.querySet,beginningOfPassWriteIndex:0,endOfPassWriteIndex:1});const n=e.beginComputePass(i);this._dispatchDrift(n,0,s),this._dispatchForce(n,t),this._dispatchKick(n,0,s),this._dispatchDrift(n,1,s),this._dispatchForce(n,t),this._dispatchKick(n,1,s),this._dispatchDrift(n,2,s),this._dispatchForce(n,t),this._dispatchKick(n,2,s),this._dispatchDrift(n,3,s),n.end(),this._resolveTimestamps(e)}_encodeLeapfrog(e,t,s){const i={};this.hasTimestamps&&this.querySet&&(i.timestampWrites={querySet:this.querySet,beginningOfPassWriteIndex:0,endOfPassWriteIndex:1});const n=e.beginComputePass(i);this._dispatchDrift(n,4,s),this._dispatchForce(n,t),this._dispatchKick(n,3,s),this._dispatchDrift(n,4,s),n.end(),this._resolveTimestamps(e)}_resolveTimestamps(e){!this.hasTimestamps||!this.querySet||!this.timestampBuf||!this.readbackBuf||(e.resolveQuerySet(this.querySet,0,2,this.timestampBuf,0),e.copyBufferToBuffer(this.timestampBuf,0,this.readbackBuf,0,16))}async readGpuMs(){if(!this.readbackBuf)return 0;await this.readbackBuf.mapAsync(GPUMapMode.READ);const e=new BigUint64Array(this.readbackBuf.getMappedRange()),t=Number(e[1]-e[0]);return this.readbackBuf.unmap(),this.lastGpuMs=t/1e6,this.lastGpuMs}get N(){return this.params.N}}function P(){const o=1-Math.random(),e=Math.random();return Math.sqrt(-2*Math.log(o))*Math.cos(2*Math.PI*e)}function I(o){return{positions:new Float32Array(o*4),velocities:new Float32Array(o*4)}}function z({N:o,G:e},t={}){const{centralMass:s=1e3,diskRadius:i=160,diskHeight:n=8,spinDir:a=1,cx:r=0,cy:l=0,cz:c=0,vx:h=0,vy:u=0,vz:d=0}=t,m=I(o),{positions:f,velocities:v}=m;f[0]=r,f[1]=l,f[2]=c,f[3]=s,v[0]=h,v[1]=u,v[2]=d,v[3]=0;for(let p=1;p<o;p++){const _=Math.random(),g=i*-Math.log(1-_*.99)*.3,y=Math.random()*2*Math.PI,b=Math.floor(Math.random()*2)*Math.PI,x=y+b*.2+g*.015,S=r+g*Math.cos(x),A=c+g*Math.sin(x),F=l+P()*n,L=.5+Math.random()*1;f[p*4+0]=S,f[p*4+1]=F,f[p*4+2]=A,f[p*4+3]=L;const V=s+p*L*.5,T=Math.sqrt(e*V/Math.max(g,5)),E=.08*T;v[p*4+0]=h+a*(-Math.sin(x)*T+P()*E),v[p*4+1]=u+P()*E*.3,v[p*4+2]=d+a*(Math.cos(x)*T+P()*E),v[p*4+3]=0}return m}function te({N:o,G:e}){const t=Math.floor(o/2),s=z({N:t,G:e},{centralMass:800,diskRadius:120,spinDir:1,cx:-180,cz:0,vx:.6,vz:.2}),i=z({N:o-t,G:e},{centralMass:800,diskRadius:120,spinDir:-1,cx:180,cz:0,vx:-.6,vz:-.2}),n=I(o);return n.positions.set(s.positions,0),n.positions.set(i.positions,t*4),n.velocities.set(s.velocities,0),n.velocities.set(i.velocities,t*4),n}function se({N:o,G:e},t={}){const{totalMass:s=o*1,a:i=60}=t,n=I(o),{positions:a,velocities:r}=n,l=s/o,c=Math.sqrt(e*s/i);for(let h=0;h<o;h++){const u=Math.random(),d=i/Math.sqrt(Math.pow(u,-2/3)-1),m=2*Math.random()-1,f=Math.sqrt(1-m*m),v=2*Math.PI*Math.random();a[h*4+0]=d*f*Math.cos(v),a[h*4+1]=d*m,a[h*4+2]=d*f*Math.sin(v),a[h*4+3]=l;const p=c*.35;r[h*4+0]=P()*p,r[h*4+1]=P()*p,r[h*4+2]=P()*p,r[h*4+3]=0}return n}function ie({N:o,G:e}){const t=I(o),{positions:s,velocities:i}=t,n=2e3;s[0]=0,s[1]=0,s[2]=0,s[3]=n,i[0]=0,i[1]=0,i[2]=0,i[3]=0;const a=[{r:40,spread:3,count:Math.floor(o*.03),mass:50},{r:80,spread:4,count:Math.floor(o*.04),mass:80},{r:130,spread:8,count:Math.floor(o*.1),mass:1.5},{r:200,spread:10,count:Math.floor(o*.15),mass:1.2},{r:300,spread:20,count:Math.floor(o*.35),mass:1}];let r=1;for(const l of a){const c=Math.min(l.count,o-r);for(let h=0;h<c&&r<o;h++){const u=Math.random()*2*Math.PI,d=l.r+(Math.random()-.5)*l.spread*2,m=(Math.random()-.5)*.2,f=d*Math.cos(u),v=d*Math.sin(u),p=d*Math.sin(m);s[r*4+0]=f,s[r*4+1]=p,s[r*4+2]=v,s[r*4+3]=l.mass;const _=Math.sqrt(e*n/d);i[r*4+0]=-Math.sin(u)*_,i[r*4+1]=0,i[r*4+2]=Math.cos(u)*_,i[r*4+3]=0,r++}}for(;r<o;r++){const l=160+Math.random()*60,c=Math.random()*2*Math.PI;s[r*4+0]=l*Math.cos(c),s[r*4+1]=(Math.random()-.5)*5,s[r*4+2]=l*Math.sin(c),s[r*4+3]=.3+Math.random()*.4;const h=Math.sqrt(e*n/l);i[r*4+0]=-Math.sin(c)*h,i[r*4+1]=0,i[r*4+2]=Math.cos(c)*h,i[r*4+3]=0}return t}function ne({N:o,G:e}){const t=I(o),{positions:s,velocities:i}=t,n=5e3;s[0]=0,s[1]=0,s[2]=0,s[3]=n,i[0]=0,i[1]=0,i[2]=0,i[3]=0;for(let a=1;a<o;a++){const r=20+Math.random()*200,l=2*Math.random()-1,c=Math.sqrt(1-l*l),h=2*Math.PI*Math.random();s[a*4+0]=r*c*Math.cos(h),s[a*4+1]=r*l,s[a*4+2]=r*c*Math.sin(h),s[a*4+3]=.5+Math.random();const u=Math.sqrt(e*n/r),d=[-Math.sin(h),0,Math.cos(h)];i[a*4+0]=d[0]*u*.8+P()*u*.1,i[a*4+1]=d[1]*u*.8+P()*u*.1,i[a*4+2]=d[2]*u*.8+P()*u*.1,i[a*4+3]=0}return t}function re({N:o}){const e=I(o),{positions:t,velocities:s}=e;for(let i=0;i<o;i++){const n=Math.random()*5,a=2*Math.random()-1,r=Math.sqrt(1-a*a),l=2*Math.PI*Math.random(),c=r*Math.cos(l),h=a,u=r*Math.sin(l);t[i*4+0]=n*c+P()*.5,t[i*4+1]=n*h+P()*.5,t[i*4+2]=n*u+P()*.5,t[i*4+3]=.3+Math.random()*1.5;const d=1+Math.random()*3;s[i*4+0]=c*d+P()*.3,s[i*4+1]=h*d+P()*.3,s[i*4+2]=u*d+P()*.3,s[i*4+3]=0}return e}function ae(o,e){switch(o){case"galaxy":return z(e);case"collision":return te(e);case"cluster":return se(e);case"solar":return ie(e);case"blackhole":return ne(e);case"bigbang":return re(e);default:return z(e)}}class oe{_history=[];_baseKE=0;_samples=0;computeKE(e,t,s){let i=0;for(let n=0;n<s;n++){const a=e[n*4+3],r=t[n*4+0],l=t[n*4+1],c=t[n*4+2];i+=.5*a*(r*r+l*l+c*c)}return i}record(e){this._samples===0&&(this._baseKE=e),this._samples++,this._history.push(e),this._history.length>300&&this._history.shift()}get drift(){if(this._baseKE===0)return 0;const e=this._history[this._history.length-1]??0;return Math.abs((e-this._baseKE)/this._baseKE)*100}get latestKE(){return this._history[this._history.length-1]??0}get history(){return this._history}reset(){this._history=[],this._baseKE=0,this._samples=0}}const le=`// ─────────────────────────────────────────────────────────────────────────────
// Bloom Downsample — 13-tap filter (Jimenez 2014 / UE4 method)
//
// First pass: extract bright regions above threshold.
// Subsequent passes: downsample with anti-flicker 13-tap filter.
// ─────────────────────────────────────────────────────────────────────────────

struct BloomParams {
  texel_size: vec2f,  // 1 / source_texture_size
  threshold:  f32,    // luminance threshold (first pass only)
  knee:       f32,    // soft knee width
}

@group(0) @binding(0) var<uniform> bp:      BloomParams;
@group(0) @binding(1) var          smp:     sampler;
@group(0) @binding(2) var          src_tex: texture_2d<f32>;

// Fullscreen triangle output
struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0)       uv:  vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vtx: u32) -> VSOut {
  // Large triangle covering NDC
  let x = f32((vtx << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vtx & 2u) * 2.0 - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv  = vec2f((x + 1.0) * 0.5, (1.0 - y) * 0.5);
  return out;
}

fn luminance(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// Soft-knee threshold for smooth bloom onset
fn threshold_curve(c: vec4f) -> vec4f {
  let lum  = luminance(c.rgb);
  let knee = bp.knee;
  let thr  = bp.threshold;
  var ramp = 0.0;
  if (lum > thr + knee) {
    ramp = 1.0;
  } else if (lum > thr - knee) {
    ramp = clamp((lum - (thr - knee)) / (2.0 * knee), 0.0, 1.0);
  }
  return c * ramp;
}

@fragment
fn fs_threshold(in: VSOut) -> @location(0) vec4f {
  // Simple box sample for threshold pass
  let t   = bp.texel_size;
  let uv  = in.uv;
  let col = textureSample(src_tex, smp, uv);
  return threshold_curve(col);
}

@fragment
fn fs_downsample(in: VSOut) -> @location(0) vec4f {
  let t  = bp.texel_size;
  let uv = in.uv;

  // 13-tap Karis average to reduce fireflies
  let a = textureSample(src_tex, smp, uv + vec2f(-2.0, -2.0) * t);
  let b = textureSample(src_tex, smp, uv + vec2f( 0.0, -2.0) * t);
  let c = textureSample(src_tex, smp, uv + vec2f( 2.0, -2.0) * t);
  let d = textureSample(src_tex, smp, uv + vec2f(-1.0, -1.0) * t);
  let e = textureSample(src_tex, smp, uv + vec2f( 1.0, -1.0) * t);
  let f = textureSample(src_tex, smp, uv + vec2f(-2.0,  0.0) * t);
  let g = textureSample(src_tex, smp, uv + vec2f( 0.0,  0.0) * t);
  let h = textureSample(src_tex, smp, uv + vec2f( 2.0,  0.0) * t);
  let i = textureSample(src_tex, smp, uv + vec2f(-1.0,  1.0) * t);
  let j = textureSample(src_tex, smp, uv + vec2f( 1.0,  1.0) * t);
  let k = textureSample(src_tex, smp, uv + vec2f(-2.0,  2.0) * t);
  let l = textureSample(src_tex, smp, uv + vec2f( 0.0,  2.0) * t);
  let m = textureSample(src_tex, smp, uv + vec2f( 2.0,  2.0) * t);

  // Weighted sum: inner 2×2=0.5, outer edges=0.25, outer corners=0.125, center=0.125
  return (d + e + i + j) * 0.125
       + (b + f + h + l) * 0.0625
       + (a + c + k + m) * 0.03125
       + g               * 0.125;
}
`,ce=`// ─────────────────────────────────────────────────────────────────────────────
// Bloom Upsample — 9-tap tent filter (bi-linear upscale + additive blend)
// ─────────────────────────────────────────────────────────────────────────────

struct UpsampleParams {
  texel_size:    vec2f,
  filter_radius: f32,   // controls blur spread (0.5 – 2.0)
  _pad:          f32,
}

@group(0) @binding(0) var<uniform> up:      UpsampleParams;
@group(0) @binding(1) var          smp:     sampler;
@group(0) @binding(2) var          src_tex: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0)       uv:  vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vtx: u32) -> VSOut {
  let x = f32((vtx << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vtx & 2u) * 2.0 - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv  = vec2f((x + 1.0) * 0.5, (1.0 - y) * 0.5);
  return out;
}

@fragment
fn fs_upsample(in: VSOut) -> @location(0) vec4f {
  let t  = up.texel_size * up.filter_radius;
  let uv = in.uv;

  // 3×3 tent filter — 9 taps
  let a = textureSample(src_tex, smp, uv + vec2f(-1.0,  1.0) * t);
  let b = textureSample(src_tex, smp, uv + vec2f( 0.0,  1.0) * t) * 2.0;
  let c = textureSample(src_tex, smp, uv + vec2f( 1.0,  1.0) * t);
  let d = textureSample(src_tex, smp, uv + vec2f(-1.0,  0.0) * t) * 2.0;
  let e = textureSample(src_tex, smp, uv + vec2f( 0.0,  0.0) * t) * 4.0;
  let f = textureSample(src_tex, smp, uv + vec2f( 1.0,  0.0) * t) * 2.0;
  let g = textureSample(src_tex, smp, uv + vec2f(-1.0, -1.0) * t);
  let h = textureSample(src_tex, smp, uv + vec2f( 0.0, -1.0) * t) * 2.0;
  let k = textureSample(src_tex, smp, uv + vec2f( 1.0, -1.0) * t);
  // Sum = 1+2+1+2+4+2+1+2+1 = 16
  return (a + b + c + d + e + f + g + h + k) / 16.0;
}
`,W=5;class he{device;sampler;levels=[];levelViews=[];thresholdPipeline;downsamplePipeline;upsamplePipeline;downParams=[];upParams=[];downBGL;upBGL;_downBGs=[];_upBGs=[];levels_=W;get outputView(){return this.levelViews[0]}constructor(e){this.device=e,this.sampler=e.createSampler({magFilter:"linear",minFilter:"linear",mipmapFilter:"linear",addressModeU:"clamp-to-edge",addressModeV:"clamp-to-edge"}),this._buildPipelines()}_buildPipelines(){const{device:e}=this,t=k(e,le,"bloom_down"),s=k(e,ce,"bloom_up");this.downBGL=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,sampler:{type:"filtering"}},{binding:2,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float"}}]}),this.upBGL=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,sampler:{type:"filtering"}},{binding:2,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float"}}]});const i=[{format:"rgba16float"}],n={topology:"triangle-list"},a=(r,l,c)=>e.createRenderPipeline({layout:e.createPipelineLayout({bindGroupLayouts:[c]}),vertex:{module:r,entryPoint:"vs_main"},fragment:{module:r,entryPoint:l,targets:i},primitive:n});this.thresholdPipeline=a(t,"fs_threshold",this.downBGL),this.downsamplePipeline=a(t,"fs_downsample",this.downBGL),this.upsamplePipeline=a(s,"fs_upsample",this.upBGL)}resize(e,t,s=W,i){this.levels.forEach(r=>r.destroy()),this.levels=[],this.levelViews=[],this.downParams.forEach(r=>r.destroy()),this.upParams.forEach(r=>r.destroy()),this.downParams=[],this.upParams=[],this.levels_=s;let n=e,a=t;for(let r=0;r<s;r++){n=Math.max(1,Math.floor(n/(r===0?1:2))),a=Math.max(1,Math.floor(a/(r===0?1:2)));const l=this.device.createTexture({label:`bloom_level_${r}`,size:[n,a,1],format:"rgba16float",usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});this.levels.push(l),this.levelViews.push(l.createView());const c=r===0?e:Math.max(1,Math.floor(e/Math.pow(2,r-1))),h=r===0?t:Math.max(1,Math.floor(t/Math.pow(2,r-1))),u=G(this.device,16,`bloom_dp_${r}`);B(this.device,u,new Float32Array([1/c,1/h,.9,.3])),this.downParams.push(u);const d=G(this.device,16,`bloom_up_${r}`);B(this.device,d,new Float32Array([1/n,1/a,.5,0])),this.upParams.push(d)}this._downBGs=[],this._upBGs=[];for(let r=0;r<s;r++){const l=r===0?i:this.levelViews[r-1];this._downBGs.push(this._makeBG(this.downBGL,this.downParams[r],l)),this._upBGs.push(this._makeBG(this.upBGL,this.upParams[r],this.levelViews[r]))}}_makeBG(e,t,s){return this.device.createBindGroup({layout:e,entries:[{binding:0,resource:{buffer:t}},{binding:1,resource:this.sampler},{binding:2,resource:s}]})}encode(e){const t=this.levels_;{const s=e.beginRenderPass({colorAttachments:[{view:this.levelViews[0],loadOp:"clear",storeOp:"store",clearValue:{r:0,g:0,b:0,a:0}}]});s.setPipeline(this.thresholdPipeline),s.setBindGroup(0,this._downBGs[0]),s.draw(3),s.end()}for(let s=1;s<t;s++){const i=e.beginRenderPass({colorAttachments:[{view:this.levelViews[s],loadOp:"clear",storeOp:"store",clearValue:{r:0,g:0,b:0,a:0}}]});i.setPipeline(this.downsamplePipeline),i.setBindGroup(0,this._downBGs[s]),i.draw(3),i.end()}for(let s=t-1;s>0;s--){const i=e.beginRenderPass({colorAttachments:[{view:this.levelViews[s-1],loadOp:"load",storeOp:"store"}]});i.setPipeline(this.upsamplePipeline),i.setBindGroup(0,this._upBGs[s]),i.draw(3),i.end()}}}const ue=`// ─────────────────────────────────────────────────────────────────────────────
// Trail Fade Pass — multiply trail texture by decay factor each frame.
// Renders a fullscreen quad that multiplies all pixels by \`decay\`.
// After this pass, new particles are drawn additively on top.
// ─────────────────────────────────────────────────────────────────────────────

struct FadeParams {
  decay: f32,    // 0.95 – 0.99 typical
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> fp:      FadeParams;
@group(0) @binding(1) var          smp:     sampler;
@group(0) @binding(2) var          src_tex: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0)       uv:  vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vtx: u32) -> VSOut {
  let x = f32((vtx << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vtx & 2u) * 2.0 - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv  = vec2f((x + 1.0) * 0.5, (1.0 - y) * 0.5);
  return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let col = textureSample(src_tex, smp, in.uv);
  return col * fp.decay;
}
`;class de{device;trailTex;trailView;fadePipeline;fadeBGL;fadeParamBuf;sampler;_trailAView;_bgA;_bgB;decay=.97;constructor(e){this.device=e,this.sampler=e.createSampler({magFilter:"linear",minFilter:"linear"}),this._buildPipeline()}_buildPipeline(){const{device:e}=this,t=k(e,ue,"trail_fade");this.fadeBGL=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,sampler:{type:"filtering"}},{binding:2,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float"}}]}),this.fadePipeline=e.createRenderPipeline({layout:e.createPipelineLayout({bindGroupLayouts:[this.fadeBGL]}),vertex:{module:t,entryPoint:"vs_main"},fragment:{module:t,entryPoint:"fs_main",targets:[{format:"rgba16float"}]},primitive:{topology:"triangle-list"}}),this.fadeParamBuf=G(e,16,"trail_params"),this._writeDecay()}_writeDecay(){B(this.device,this.fadeParamBuf,new Float32Array([this.decay,0,0,0]))}resize(e,t){this.trailTex?.destroy(),this.trailTex=this.device.createTexture({label:"trail",size:[e,t,1],format:"rgba16float",usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST}),this.trailView=this.trailTex.createView()}setDecay(e){this.decay=Math.max(0,Math.min(.9999,e)),this._writeDecay()}setViews(e,t){this._trailAView=e,this._bgA=this.device.createBindGroup({layout:this.fadeBGL,entries:[{binding:0,resource:{buffer:this.fadeParamBuf}},{binding:1,resource:this.sampler},{binding:2,resource:e}]}),this._bgB=this.device.createBindGroup({layout:this.fadeBGL,entries:[{binding:0,resource:{buffer:this.fadeParamBuf}},{binding:1,resource:this.sampler},{binding:2,resource:t}]})}encodeFade(e){this._writeDecay()}encodeFadeFrom(e,t,s,i,n){const a=t===this._trailAView?this._bgA:this._bgB,r=e.beginRenderPass({colorAttachments:[{view:s,loadOp:"clear",storeOp:"store",clearValue:{r:0,g:0,b:0,a:0}}]});r.setPipeline(this.fadePipeline),r.setBindGroup(0,a),r.draw(3),r.end()}}const fe=`// ─────────────────────────────────────────────────────────────────────────────
// Particle Billboard Renderer — Gaussian splats, blackbody colours, HDR
// ─────────────────────────────────────────────────────────────────────────────

// WGSL alignment rules: vec3f requires 16-byte alignment, vec2f requires 8.
// All offsets here are manually verified.
struct RenderParams {
  proj:           mat4x4<f32>,  // offset   0, size 64
  view:           mat4x4<f32>,  // offset  64, size 64
  screen_size:    vec2f,        // offset 128, size  8
  particle_scale: f32,          // offset 136, size  4
  max_speed:      f32,          // offset 140, size  4
  time:           f32,          // offset 144, size  4
  _pad0:          f32,          // offset 148, size  4
  _pad1:          f32,          // offset 152, size  4
  _pad2:          f32,          // offset 156, size  4
  // Total: 160 bytes
}

@group(0) @binding(0) var<uniform>       rp:         RenderParams;
@group(0) @binding(1) var<storage, read> positions:  array<vec4f>; // xyz=pos, w=mass
@group(0) @binding(2) var<storage, read> velocities: array<vec4f>; // xyz=vel

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv:   vec2f,
  @location(1) color: vec4f,  // HDR RGB + alpha
}

// Blackbody approximation: t ∈ [0,1] → stellar colour
fn blackbody(t: f32) -> vec3f {
  let cold = vec3f(1.0, 0.35, 0.08);  // M-type red
  let mid  = vec3f(1.0, 0.92, 0.70);  // G-type yellow-white
  let hot  = vec3f(0.65, 0.78, 1.0);  // O-type blue-white
  if (t < 0.5) {
    return mix(cold, mid, t * 2.0);
  }
  return mix(mid, hot, (t - 0.5) * 2.0);
}

@vertex
fn vs_main(
  @builtin(vertex_index)   vtx:  u32,
  @builtin(instance_index) inst: u32,
) -> VertexOut {
  // Quad corners — 6 verts (2 triangles), CCW
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f( 1.0, -1.0), vec2f(-1.0,  1.0),
    vec2f(-1.0,  1.0), vec2f( 1.0, -1.0), vec2f( 1.0,  1.0),
  );
  let uv   = corners[vtx];
  let pos  = positions[inst];
  let vel  = velocities[inst];

  // View-space billboard: transform center, then offset in view-XY (screen-aligned)
  let view_center = rp.view * vec4f(pos.xyz, 1.0);
  let clip_center = rp.proj * view_center;

  // Pixel radius: proportional to mass^(1/3), clamped to reasonable screen size
  let radius_px = clamp(pow(max(pos.w, 0.001), 0.33) * rp.particle_scale, 1.0, 32.0);

  // NDC offset (perspective-correct screen-space billboard)
  let ndc_off = uv * radius_px * (2.0 / rp.screen_size) * clip_center.w;

  // Colour from kinetic energy (speed → temperature)
  let speed = length(vel.xyz);
  let t     = clamp(speed / max(rp.max_speed, 0.001), 0.0, 1.0);
  let rgb   = blackbody(t);
  // HDR brightness from mass (log scale so black holes really glow)
  let br    = 1.0 + log(max(pos.w, 1.0)) * 1.5;

  var out: VertexOut;
  out.pos   = clip_center + vec4f(ndc_off, 0.0, 0.0);
  out.uv    = uv;
  out.color = vec4f(rgb * br, 1.0);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
  let r2    = dot(in.uv, in.uv);
  if (r2 > 1.0) { discard; }
  let alpha = exp(-r2 * 3.5);  // Gaussian falloff
  return vec4f(in.color.rgb * alpha, alpha);
}
`,X=160,pe=X/4;class me{device;pipeline;bgl;rpBuf;rpData=new Float32Array(pe);bindGroup;N=0;particleScale=3;maxSpeed=5;constructor(e,t="rgba16float"){this.device=e,this.rpBuf=G(e,X,"render_params"),this.bgl=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.VERTEX,buffer:{type:"read-only-storage"}},{binding:2,visibility:GPUShaderStage.VERTEX,buffer:{type:"read-only-storage"}}]});const s=k(e,fe,"particles");this.pipeline=e.createRenderPipeline({label:"particles",layout:e.createPipelineLayout({bindGroupLayouts:[this.bgl]}),vertex:{module:s,entryPoint:"vs_main"},fragment:{module:s,entryPoint:"fs_main",targets:[{format:t,blend:{color:{srcFactor:"one",dstFactor:"one",operation:"add"},alpha:{srcFactor:"one",dstFactor:"one",operation:"add"}}}]},primitive:{topology:"triangle-list"}})}setBuffers(e,t){this.N=t,this.bindGroup=this.device.createBindGroup({layout:this.bgl,entries:[{binding:0,resource:{buffer:this.rpBuf}},{binding:1,resource:{buffer:e.positions}},{binding:2,resource:{buffer:e.velocities}}]})}updateParams(e,t,s,i,n){const a=this.rpData;a.set(e,0),a.set(t,16),a[32]=s,a[33]=i,a[34]=this.particleScale,a[35]=this.maxSpeed,a[36]=n,B(this.device,this.rpBuf,a)}encode(e){!this.bindGroup||this.N===0||(e.setPipeline(this.pipeline),e.setBindGroup(0,this.bindGroup),e.draw(6,this.N))}}const ge=`// ─────────────────────────────────────────────────────────────────────────────
// Composite Pass — combine trail + bloom → ACES tonemap → sRGB output
// ─────────────────────────────────────────────────────────────────────────────

struct CompositeParams {
  bloom_strength: f32,
  exposure:       f32,
  _pad:           vec2f,
}

@group(0) @binding(0) var<uniform> cp:         CompositeParams;
@group(0) @binding(1) var          smp:        sampler;
@group(0) @binding(2) var          trail_tex:  texture_2d<f32>;  // HDR accumulated trails
@group(0) @binding(3) var          bloom_tex:  texture_2d<f32>;  // bloom mip level 0
@group(0) @binding(4) var          bg_tex:     texture_2d<f32>;  // procedural starfield

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0)       uv:  vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vtx: u32) -> VSOut {
  let x = f32((vtx << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vtx & 2u) * 2.0 - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv  = vec2f((x + 1.0) * 0.5, (1.0 - y) * 0.5);
  return out;
}

// ACES filmic tonemapping (Hill 2017 approximation)
fn aces_filmic(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

// Linear to sRGB gamma
fn linear_to_srgb(c: vec3f) -> vec3f {
  return select(
    1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055,
    c * 12.92,
    c < vec3f(0.0031308)
  );
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let trail = textureSample(trail_tex, smp, in.uv);
  let bloom = textureSample(bloom_tex, smp, in.uv);
  let bg    = textureSample(bg_tex,    smp, in.uv);

  // Compose: background behind particles, bloom on top
  var hdr = bg.rgb * max(0.0, 1.0 - trail.a);
  hdr += trail.rgb;
  hdr += bloom.rgb * cp.bloom_strength;

  // Exposure adjustment
  hdr *= cp.exposure;

  // Tonemap + gamma
  let ldr = linear_to_srgb(aces_filmic(hdr));
  return vec4f(ldr, 1.0);
}
`,ve=`// ─────────────────────────────────────────────────────────────────────────────
// Procedural Deep-Field Background
// Generates a starfield with nebula-like wisps using hash + noise.
// ─────────────────────────────────────────────────────────────────────────────

struct BgParams {
  inv_proj_view: mat4x4<f32>,   // offset   0, size 64
  time:          f32,            // offset  64, size  4
  _pad0:         f32,            // offset  68, size  4
  _pad1:         f32,            // offset  72, size  4
  _pad2:         f32,            // offset  76, size  4
  // Total: 80 bytes
}

@group(0) @binding(0) var<uniform> bg: BgParams;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0)       uv:  vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vtx: u32) -> VSOut {
  let x = f32((vtx << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vtx & 2u) * 2.0 - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv  = vec2f((x + 1.0) * 0.5, (1.0 - y) * 0.5);
  return out;
}

// ── Hash functions ──
fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(127.1, 311.7));
  q += dot(q, q + 19.19);
  return fract(q.x * q.y);
}

fn hash31(p: vec3f) -> f32 {
  var q = fract(p * vec3f(127.1, 311.7, 74.7));
  q += dot(q, q + 19.19);
  return fract(q.x * (q.y + q.z));
}

// ── Value noise ──
fn noise2(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);  // smoothstep
  return mix(
    mix(hash21(i + vec2f(0.0, 0.0)), hash21(i + vec2f(1.0, 0.0)), u.x),
    mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}

// ── Star field ──
fn starfield(uv: vec2f, scale: f32, threshold: f32) -> vec3f {
  let grid = floor(uv * scale);
  let h    = hash21(grid);
  if (h > threshold) { return vec3f(0.0); }

  let local_uv = fract(uv * scale) - 0.5;
  let d        = length(local_uv);
  let bright   = exp(-d * 60.0) * (1.0 - h / threshold);

  // Colour: mostly white-blue, some warm
  let warm = hash21(grid + 0.5) > 0.7;
  let col  = select(vec3f(0.85, 0.90, 1.0), vec3f(1.0, 0.88, 0.70), warm);
  return col * bright;
}

// ── Nebula wisps ──
fn nebula(uv: vec2f) -> vec3f {
  let n1 = noise2(uv * 3.0 + vec2f(0.0, bg.time * 0.002));
  let n2 = noise2(uv * 6.0 + vec2f(10.0, bg.time * 0.003));
  let n3 = noise2(uv * 12.0);
  let n  = n1 * 0.5 + n2 * 0.3 + n3 * 0.2;

  // Subtle colour variation: deep blue-purple nebula
  let c1 = vec3f(0.04, 0.06, 0.18);
  let c2 = vec3f(0.10, 0.03, 0.15);
  return mix(c1, c2, n) * n * 0.6;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;

  // Layer multiple star densities
  var col = vec3f(0.0);
  col += starfield(uv, 80.0,  0.004);   // dim background stars
  col += starfield(uv, 40.0,  0.003);   // mid stars
  col += starfield(uv, 15.0,  0.002);   // bright foreground stars

  // Nebula wisps
  col += nebula(uv);

  // Vignette
  let vgn = 1.0 - smoothstep(0.4, 1.0, length(uv - 0.5) * 1.4);
  col *= vgn;

  return vec4f(col, 1.0);
}
`;class be{device;canvasFormat;ctx;bloom;trails;particles;hdrTex;hdrView;trailA;trailAView;trailB;trailBView;trailPing=!0;compositePipeline;compositeBGL;compositeParamBuf;sampler;_compositeParams=new Float32Array(4);_compositeBGA;_compositeBGB;bgPipeline;bgBGL;bgTex;bgView;bgParamBuf;bgDirty=!0;_bgBindGroup;width=0;height=0;config={bloomStrength:.95,exposure:1,numBloomLevels:4};constructor(e,t,s){this.device=e,this.canvasFormat=t,this.ctx=s,this.sampler=e.createSampler({magFilter:"linear",minFilter:"linear"}),this.bloom=new he(e),this.trails=new de(e),this.particles=new me(e),this.compositeParamBuf=G(e,16,"composite_params"),this.bgParamBuf=G(e,80,"bg_params"),this._buildCompositePipeline(),this._buildBgPipeline()}_buildCompositePipeline(){const{device:e}=this,t=k(e,ge,"composite");this.compositeBGL=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,sampler:{type:"filtering"}},{binding:2,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float"}},{binding:3,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float"}},{binding:4,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float"}}]}),this.compositePipeline=e.createRenderPipeline({layout:e.createPipelineLayout({bindGroupLayouts:[this.compositeBGL]}),vertex:{module:t,entryPoint:"vs_main"},fragment:{module:t,entryPoint:"fs_main",targets:[{format:this.canvasFormat}]},primitive:{topology:"triangle-list"}})}_buildBgPipeline(){const{device:e}=this,t=k(e,ve,"background");this.bgBGL=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}}]}),this.bgPipeline=e.createRenderPipeline({layout:e.createPipelineLayout({bindGroupLayouts:[this.bgBGL]}),vertex:{module:t,entryPoint:"vs_main"},fragment:{module:t,entryPoint:"fs_main",targets:[{format:"rgba16float"}]},primitive:{topology:"triangle-list"}}),this._bgBindGroup=e.createBindGroup({layout:this.bgBGL,entries:[{binding:0,resource:{buffer:this.bgParamBuf}}]})}resize(e,t){if(this.width===e&&this.height===t)return;this.width=e,this.height=t,this.hdrTex?.destroy(),this.trailA?.destroy(),this.trailB?.destroy(),this.bgTex?.destroy();const s=n=>({label:n,size:[e,t,1],format:"rgba16float",usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});this.hdrTex=this.device.createTexture(s("hdr")),this.hdrView=this.hdrTex.createView(),this.trailA=this.device.createTexture(s("trail_a")),this.trailB=this.device.createTexture(s("trail_b")),this.trailAView=this.trailA.createView(),this.trailBView=this.trailB.createView(),this.bgTex=this.device.createTexture(s("bg")),this.bgView=this.bgTex.createView(),this.bloom.resize(e,t,this.config.numBloomLevels,this.hdrView),this.trails.setViews(this.trailAView,this.trailBView);const i=n=>this.device.createBindGroup({layout:this.compositeBGL,entries:[{binding:0,resource:{buffer:this.compositeParamBuf}},{binding:1,resource:this.sampler},{binding:2,resource:n},{binding:3,resource:this.bloom.outputView},{binding:4,resource:this.bgView}]});this._compositeBGA=i(this.trailBView),this._compositeBGB=i(this.trailAView),this.bgDirty=!0}setBuffers(e,t){this.particles.setBuffers(e,t)}encodeFrame(e,t,s){const{width:i,height:n}=this;this.particles.updateParams(t.proj,t.view,i,n,s),this.bgDirty&&(this._encodeBg(e,s),this.bgDirty=!1);const a=this.trailPing?this.trailAView:this.trailBView,r=this.trailPing?this.trailBView:this.trailAView;this.trailPing=!this.trailPing,this.trails.encodeFadeFrom(e,a,r,i,n);{const l=e.beginRenderPass({colorAttachments:[{view:r,loadOp:"load",storeOp:"store"}]});this.particles.encode(l),l.end()}{const l=e.beginRenderPass({colorAttachments:[{view:this.hdrView,loadOp:"clear",storeOp:"store",clearValue:{r:0,g:0,b:0,a:0}}]});this.particles.encode(l),l.end()}this.bloom.encode(e),this._encodeComposite(e,!this.trailPing)}_encodeBg(e,t){const s=new Float32Array(16);s[0]=s[5]=s[10]=s[15]=1;const i=new Float32Array(20);i.set(s,0),i[16]=t,B(this.device,this.bgParamBuf,i);const n=e.beginRenderPass({colorAttachments:[{view:this.bgView,loadOp:"clear",storeOp:"store",clearValue:{r:0,g:0,b:0,a:1}}]});n.setPipeline(this.bgPipeline),n.setBindGroup(0,this._bgBindGroup),n.draw(3),n.end()}_encodeComposite(e,t){this._compositeParams[0]=this.config.bloomStrength,this._compositeParams[1]=this.config.exposure,this._compositeParams[2]=0,this._compositeParams[3]=0,B(this.device,this.compositeParamBuf,this._compositeParams);const s=t?this._compositeBGA:this._compositeBGB,i=this.ctx.getCurrentTexture().createView(),n=e.beginRenderPass({colorAttachments:[{view:i,loadOp:"clear",storeOp:"store",clearValue:{r:0,g:0,b:0,a:1}}]});n.setPipeline(this.compositePipeline),n.setBindGroup(0,s),n.draw(3),n.end()}updateBg(){this.bgDirty=!0}}function ye(o,e,t,s){const i=1/Math.tan(o/2),n=1/(t-s),a=new Float32Array(16);return a[0]=i/e,a[5]=i,a[10]=(s+t)*n,a[11]=-1,a[14]=2*s*t*n,a}function _e(o,e,t){const s=e[0]-o[0],i=e[1]-o[1],n=e[2]-o[2],a=Math.sqrt(s*s+i*i+n*n),r=s/a,l=i/a,c=n/a,h=l*t[2]-c*t[1],u=c*t[0]-r*t[2],d=r*t[1]-l*t[0],m=Math.sqrt(h*h+u*u+d*d),f=h/m,v=u/m,p=d/m,_=v*c-p*l,g=p*r-f*c,y=f*l-v*r,b=new Float32Array(16);return b[0]=f,b[4]=v,b[8]=p,b[12]=-(f*o[0]+v*o[1]+p*o[2]),b[1]=_,b[5]=g,b[9]=y,b[13]=-(_*o[0]+g*o[1]+y*o[2]),b[2]=-r,b[6]=-l,b[10]=-c,b[14]=r*o[0]+l*o[1]+c*o[2],b[15]=1,b}function xe(o,e){const t=new Float32Array(16);for(let s=0;s<4;s++)for(let i=0;i<4;i++){let n=0;for(let a=0;a<4;a++)n+=o[s+a*4]*e[a+i*4];t[s+i*4]=n}return t}function Be(o){const e=new Float32Array(16),[t,s,i,n,a,r,l,c,h,u,d,m,f,v,p,_]=o,g=t*r-s*a,y=t*l-i*a,b=t*c-n*a,x=s*l-i*r,S=s*c-n*r,A=i*c-n*l,F=h*v-u*f,L=h*p-d*f,V=h*_-m*f,T=u*p-d*v,E=u*_-m*v,R=d*_-m*p,C=g*R-y*E+b*T+x*V-S*L+A*F;if(Math.abs(C)<1e-16)return o;const M=1/C;return e[0]=(r*R-l*E+c*T)*M,e[1]=(-s*R+i*E-n*T)*M,e[2]=(v*A-p*S+_*x)*M,e[3]=(-u*A+d*S-m*x)*M,e[4]=(-a*R+l*V-c*L)*M,e[5]=(t*R-i*V+n*L)*M,e[6]=(-f*A+p*b-_*y)*M,e[7]=(h*A-d*b+m*y)*M,e[8]=(a*E-r*V+c*F)*M,e[9]=(-t*E+s*V-n*F)*M,e[10]=(f*S-v*b+_*g)*M,e[11]=(-h*S+u*b-m*g)*M,e[12]=(-a*T+r*L-l*F)*M,e[13]=(t*T-s*L+i*F)*M,e[14]=(-f*x+v*y-p*g)*M,e[15]=(h*x-u*y+d*g)*M,e}class Me{theta=0;phi=.4;radius=480;target=new Float32Array([0,0,0]);autoOrbit=!0;autoOrbitSpeed=.003;fovY=Math.PI/3;near=1;far=5e4;_gyroTheta=0;_gyroPhi=0;_useGyro=!1;proj=new Float32Array(16);view=new Float32Array(16);projView=new Float32Array(16);invProjView=new Float32Array(16);eye=new Float32Array(3);update(e,t){this.autoOrbit&&!this._useGyro&&(this.theta+=this.autoOrbitSpeed*e*60);const s=this._useGyro?this.theta+this._gyroTheta:this.theta,i=this._useGyro?this._gyroPhi:this.phi,n=Math.cos(i),a=Math.sin(i),r=Math.cos(s),l=Math.sin(s);this.eye[0]=this.target[0]+this.radius*n*l,this.eye[1]=this.target[1]+this.radius*a,this.eye[2]=this.target[2]+this.radius*n*r;const c=new Float32Array([0,1,0]);this.proj=ye(this.fovY,t,this.near,this.far),this.view=_e(this.eye,this.target,c),this.projView=xe(this.proj,this.view),this.invProjView=Be(this.projView)}drag(e,t){this.theta-=e*.005,this.phi=Math.max(-Math.PI/2+.05,Math.min(Math.PI/2-.05,this.phi+t*.005))}scroll(e){this.radius=Math.max(50,Math.min(5e3,this.radius*(1+e*.001)))}setGyro(e,t,s){this._gyroTheta=e*(Math.PI/180),this._gyroPhi=t*(Math.PI/180)*.3,this._useGyro=!0}disableGyro(){this._useGyro=!1}focusOn(e,t=2){this.target.set(e)}}class Pe{fps=document.getElementById("hud-fps");nEl=document.getElementById("hud-n");intgEl=document.getElementById("hud-integrator");gpuEl=document.getElementById("hud-gpu");energyEl=document.getElementById("hud-energy");memEl=document.getElementById("hud-mem");update(e){this.fps.textContent=e.fps.toFixed(0),this.nEl.textContent=e.N.toLocaleString(),this.intgEl.textContent=e.integrator,this.gpuEl.textContent=`${e.gpuMs.toFixed(1)} ms`;const t=e.energyDrift;this.energyEl.textContent=`${t.toFixed(3)} %`,this.energyEl.style.color=t>1?"#ff4466":t>.1?"#f6d860":"#38d9f5",this.memEl.textContent=e.memLine,this.memEl.style.color=e.memWarn?"#f6d860":"#38d9f5"}}const we="roofline-canvas",Ge="roofline-toggle";class Se{canvas;ctx2d;toggle;visible=!1;peakGflops=3600;peakGBs=100;measuredGflops=0;measuredAI=80;dotHistory=[];constructor(){this.canvas=document.getElementById(we),this.ctx2d=this.canvas.getContext("2d"),this.toggle=document.getElementById(Ge),this.canvas.width=300,this.canvas.height=200,this.toggle.addEventListener("click",()=>this._toggleVisible())}_toggleVisible(){this.visible=!this.visible,this.canvas.classList.toggle("hidden",!this.visible),this.toggle.classList.toggle("active",this.visible)}update(e){const{N:t,gpuMs:s,tileSize:i=64}=e;if(s<=0)return;const n=e.useYoshida?3:1,a=t*t*20*n,r=s/1e3;this.measuredGflops=a/r/1e9,this.measuredAI=20*i/16,this.dotHistory.push({ai:this.measuredAI,gf:this.measuredGflops}),this.dotHistory.length>60&&this.dotHistory.shift(),this.visible&&this._draw()}setPeaks(e,t){this.peakGflops=e,this.peakGBs=t}_draw(){const e=this.ctx2d,t=this.canvas.width,s=this.canvas.height,i={l:38,r:12,t:12,b:28},n=t-i.l-i.r,a=s-i.t-i.b,r=.5,l=1e3,c=.1,h=this.peakGflops*3,u=g=>i.l+Math.log10(g/r)/Math.log10(l/r)*n,d=g=>i.t+a-Math.log10(g/c)/Math.log10(h/c)*a;e.clearRect(0,0,t,s),e.fillStyle="rgba(6,6,18,0.0)",e.fillRect(0,0,t,s),e.strokeStyle="rgba(80,120,255,0.12)",e.lineWidth=1;for(const g of[1,10,100]){const y=u(g);e.beginPath(),e.moveTo(y,i.t),e.lineTo(y,i.t+a),e.stroke()}for(const g of[1,10,100,1e3]){const y=d(g);y<i.t||y>i.t+a||(e.beginPath(),e.moveTo(i.l,y),e.lineTo(i.l+n,y),e.stroke())}e.strokeStyle="#38d9f5",e.lineWidth=1.5,e.setLineDash([4,3]),e.beginPath();let m=!0;for(let g=r;g<=l;g*=1.1){const y=Math.min(g*this.peakGBs,this.peakGflops),b=u(g),x=d(y);x<i.t||x>i.t+a||(m?(e.moveTo(b,x),m=!1):e.lineTo(b,x))}e.stroke(),e.setLineDash([]);const f=d(this.peakGflops);f>=i.t&&(e.strokeStyle="#a78bfa",e.lineWidth=1.5,e.beginPath(),e.moveTo(i.l,f),e.lineTo(i.l+n,f),e.stroke());const v=this.peakGflops/this.peakGBs,p=u(v),_=d(this.peakGflops);p>=i.l&&_>=i.t&&(e.fillStyle="rgba(167,139,250,0.5)",e.beginPath(),e.arc(p,_,3,0,Math.PI*2),e.fill()),e.fillStyle="rgba(80,120,255,0.6)",e.font='8px "SF Mono", monospace',e.textAlign="center";for(const g of[1,10,100])e.fillText(`${g}`,u(g),i.t+a+10);e.textAlign="right";for(const g of[1,10,100,1e3]){const y=d(g);y<i.t||y>i.t+a||e.fillText(`${g<1e3?g:"1K"}`,i.l-3,y+3)}if(e.fillStyle="rgba(56,217,245,0.5)",e.font='7px "SF Mono", monospace',e.textAlign="center",e.fillText("Arithmetic Intensity (FLOP/byte)",i.l+n/2,s-2),e.save(),e.translate(9,i.t+a/2),e.rotate(-Math.PI/2),e.fillText("GFLOP/s",0,0),e.restore(),this.measuredGflops>0){const g=u(this.measuredAI),y=d(this.measuredGflops);this.dotHistory.forEach((b,x)=>{const S=x/this.dotHistory.length*.4;e.fillStyle=`rgba(246,216,96,${S})`,e.beginPath(),e.arc(u(b.ai),d(b.gf),2,0,Math.PI*2),e.fill()}),e.fillStyle="#f6d860",e.shadowColor="#f6d860",e.shadowBlur=8,e.beginPath(),e.arc(g,y,5,0,Math.PI*2),e.fill(),e.shadowBlur=0,e.fillStyle="#f6d860",e.font='8px "SF Mono", monospace',e.textAlign="left",e.fillText(`${this.measuredGflops.toFixed(0)} GFLOP/s`,g+7,y+3)}e.fillStyle="rgba(56,217,245,0.8)",e.font='8px "SF Mono", monospace',e.textAlign="left",e.fillText("ROOFLINE",i.l,i.t-2)}}class Te{el;textEl;timer=null;cooldown=0;constructor(){this.el=document.getElementById("narrative"),this.textEl=document.getElementById("narrative-text")}analyse(e,t,s,i,n){if(this.cooldown>0)return this.cooldown--,{};const a=[];let r=0,l=0;for(let m=0;m<s;m++){const f=t[m*4],v=t[m*4+1],p=t[m*4+2],_=f*f+v*v+p*p;_>r&&(r=_,l=m)}if(Math.sqrt(r)>15&&n%300===0){const m=e[l*4],f=e[l*4+1],v=e[l*4+2];a.push({type:"ejection",pos:[m,f,v]})}if(n%120===0&&s>10){const m=Math.floor(Math.random()*s),f=Math.floor(Math.random()*s);if(m!==f){const v=e[m*4]-e[f*4],p=e[m*4+1]-e[f*4+1],_=e[m*4+2]-e[f*4+2];v*v+p*p+_*_<25&&a.push({type:"encounter"})}}if(a.length===0)return{};const h=a[0],d={ejection:["⚡ Gravitational slingshot — particle ejected at escape velocity","⚡ Three-body interaction — particle escaping the system","⚡ High-velocity ejection detected"],encounter:["✦ Close gravitational encounter detected","✦ Near-collision — watch for energy exchange","✦ Gravitational scattering event in progress"]}[h.type]??["Event detected"];return this._show(d[Math.floor(Math.random()*d.length)]),this.cooldown=180,h.pos?{ejection:h.pos}:{}}_show(e){this.timer&&clearTimeout(this.timer),this.textEl.textContent=e,this.el.classList.remove("hidden"),this.timer=setTimeout(()=>this.el.classList.add("hidden"),4e3)}}class Ee{dragging=!1;lastX=0;lastY=0;constructor(e,t){e.addEventListener("mousedown",s=>{this.dragging=!0,this.lastX=s.clientX,this.lastY=s.clientY,t.autoOrbit=!1}),window.addEventListener("mousemove",s=>{if(!this.dragging)return;const i=s.clientX-this.lastX,n=s.clientY-this.lastY;this.lastX=s.clientX,this.lastY=s.clientY,t.drag(i,n)}),window.addEventListener("mouseup",()=>{this.dragging=!1}),e.addEventListener("wheel",s=>{s.preventDefault(),t.scroll(s.deltaY)},{passive:!1})}}class Le{lastTouches=[];lastPinchDist=0;constructor(e,t){e.addEventListener("touchstart",s=>{s.preventDefault(),this.lastTouches=Array.from(s.touches),s.touches.length===2&&(this.lastPinchDist=this._dist(s.touches[0],s.touches[1]),t.autoOrbit=!1),s.touches.length===1&&(t.autoOrbit=!1)},{passive:!1}),e.addEventListener("touchmove",s=>{if(s.preventDefault(),s.touches.length===1&&this.lastTouches.length===1){const i=s.touches[0].clientX-this.lastTouches[0].clientX,n=s.touches[0].clientY-this.lastTouches[0].clientY;t.drag(i,n)}if(s.touches.length===2&&this.lastTouches.length>=2){const i=this._dist(s.touches[0],s.touches[1]),n=this.lastPinchDist-i;t.scroll(n*2),this.lastPinchDist=i}this.lastTouches=Array.from(s.touches)},{passive:!1}),e.addEventListener("touchend",s=>{this.lastTouches=Array.from(s.touches)},{passive:!1})}_dist(e,t){const s=e.clientX-t.clientX,i=e.clientY-t.clientY;return Math.sqrt(s*s+i*i)}}class ke{enabled=!1;camera;listener=null;constructor(e){this.camera=e}async enable(){if(typeof DeviceOrientationEvent.requestPermission=="function")try{if(await DeviceOrientationEvent.requestPermission()!=="granted")return!1}catch{return!1}return this.listener=e=>{e.alpha===null||e.beta===null||e.gamma===null||(this.camera.setGyro(e.alpha,e.beta,e.gamma??0),this.camera.autoOrbit=!1)},window.addEventListener("deviceorientation",this.listener),this.enabled=!0,!0}disable(){this.listener&&window.removeEventListener("deviceorientation",this.listener),this.camera.disableGyro(),this.enabled=!1}get isEnabled(){return this.enabled}}class Ae{frameTimes=[];gpuTimes=[];len=60;recordFrame(e){this.frameTimes.push(e),this.frameTimes.length>this.len&&this.frameTimes.shift()}recordGpu(e){this.gpuTimes.push(e),this.gpuTimes.length>this.len&&this.gpuTimes.shift()}get avgFrameMs(){return this.frameTimes.length?this.frameTimes.reduce((e,t)=>e+t,0)/this.frameTimes.length:0}get avgGpuMs(){return this.gpuTimes.length?this.gpuTimes.reduce((e,t)=>e+t,0)/this.gpuTimes.length:0}get fps(){const e=this.avgFrameMs;return e>0?1e3/e:0}}class Fe{ctx=null;oscillators=[];gainNode=null;masterGain=null;enabled=!1;toggle(){this.enabled?this._stop():this._start()}_start(){this.ctx=new AudioContext;const{ctx:e}=this;this.masterGain=e.createGain(),this.masterGain.gain.setValueAtTime(0,e.currentTime),this.masterGain.gain.linearRampToValueAtTime(.15,e.currentTime+2),this.masterGain.connect(e.destination);const t=e.createDelay(2);t.delayTime.value=.8;const s=e.createGain();s.gain.value=.3,t.connect(s),s.connect(t),t.connect(this.masterGain),this.gainNode=e.createGain(),this.gainNode.gain.value=.4,this.gainNode.connect(t),this.gainNode.connect(this.masterGain);const i=[55,82.4,110,164.8,220];this.oscillators=i.map((n,a)=>{const r=e.createOscillator();r.type=a%2===0?"sine":"triangle",r.frequency.value=n;const l=e.createGain();return l.gain.value=.15/(a+1),r.connect(l),l.connect(this.gainNode),r.start(),r}),this.enabled=!0}_stop(){this.ctx&&(this.masterGain?.gain.linearRampToValueAtTime(0,this.ctx.currentTime+.5),setTimeout(()=>{this.oscillators.forEach(e=>{try{e.stop()}catch{}}),this.oscillators=[],this.ctx?.close(),this.ctx=null},600),this.enabled=!1)}update(e,t){if(!this.enabled||!this.ctx||!this.gainNode)return;const s=Math.min(.8,Math.log1p(t/1e3)*.1);this.gainNode.gain.setTargetAtTime(s,this.ctx.currentTime,.5),this.oscillators.forEach((i,n)=>{const a=Math.sin(this.ctx.currentTime*.1+n)*e*3;i.detune.setTargetAtTime(a,this.ctx.currentTime,.3)})}get isEnabled(){return this.enabled}}function Ve(o,e="nbody.png"){o.toBlob(t=>{if(!t)return;const s=URL.createObjectURL(t),i=document.createElement("a");i.href=s,i.download=e,i.click(),URL.revokeObjectURL(s)},"image/png")}const w={scene:"galaxy",N:8192,G:1,softening:2,dt:.1,bloom:.95,trails:.97,size:3};function Oe(o){return"#"+new URLSearchParams({s:o.scene,n:String(o.N),g:String(o.G),sf:String(o.softening),dt:String(o.dt),y:o.yoshida?"1":"0",b:String(o.bloom),tr:String(o.trails),sz:String(o.size)}).toString()}function Ie(o){const e=new URLSearchParams(o.replace(/^#/,"")),t=(s,i)=>e.get(s)??i;return{scene:t("s",w.scene),N:Math.max(512,Math.min(16384,parseInt(t("n",String(w.N)))||w.N)),G:parseFloat(t("g",String(w.G)))||w.G,softening:parseFloat(t("sf",String(w.softening)))||w.softening,dt:parseFloat(t("dt",String(w.dt)))||w.dt,yoshida:t("y","1")==="1",bloom:parseFloat(t("b",String(w.bloom)))||w.bloom,trails:parseFloat(t("tr",String(w.trails)))||w.trails,size:parseFloat(t("sz",String(w.size)))||w.size}}function Re(){return Ie(window.location.hash)}function Y(o){history.replaceState(null,"",Oe(o))}const ze={ultra:{tier:"ultra",N:10240,useYoshida:!0,bloomLevels:4,trailDecay:.97},high:{tier:"high",N:8192,useYoshida:!0,bloomLevels:4,trailDecay:.97},medium:{tier:"medium",N:4096,useYoshida:!1,bloomLevels:3,trailDecay:.96},low:{tier:"low",N:2048,useYoshida:!1,bloomLevels:2,trailDecay:.95}};function H(o){return{...ze[o]}}class Ue{_tier;_config;_frameHistory=[];_histLen=90;_cooldown=0;onTierChange;constructor(e="high"){this._tier=e,this._config=H(e)}get config(){return this._config}get tier(){return this._tier}update(e){if(this._frameHistory.push(e),this._frameHistory.length>this._histLen&&this._frameHistory.shift(),this._cooldown>0){this._cooldown--;return}if(this._frameHistory.length<30)return;const t=this._frameHistory.reduce((s,i)=>s+i,0)/this._frameHistory.length;t>22?this._stepDown():t<5&&this._tier!=="ultra"&&this._stepUp()}setTier(e){this._tier=e,this._config=H(e),this._frameHistory=[],this._cooldown=300,this.onTierChange?.(this._config)}_stepDown(){const e=["ultra","high","medium","low"],t=e.indexOf(this._tier);t<e.length-1&&this.setTier(e[t+1])}_stepUp(){const e=["ultra","high","medium","low"],t=e.indexOf(this._tier);t>0&&this.setTier(e[t-1])}}class Ne{gpuThresholdMB;totalThresholdMB;onExceed;_gpuBytes=0;_triggered=!1;constructor(e=350,t=1200){this.gpuThresholdMB=e,this.totalThresholdMB=t}setGpuBytes(e){this._gpuBytes=e}get gpuMB(){return this._gpuBytes/(1024*1024)}get jsMB(){const e=performance.memory;return e?e.usedJSHeapSize/(1024*1024):-1}get totalMB(){const e=this.jsMB;return this.gpuMB+(e>=0?e:0)}check(){const e={gpuMB:this.gpuMB,jsMB:this.jsMB,totalMB:this.totalMB};if(!this._triggered){const t=e.gpuMB>this.gpuThresholdMB,s=e.jsMB>=0&&e.totalMB>this.totalThresholdMB;(t||s)&&(this._triggered=!0,this.onExceed?.(e))}return e}hudLine(e){return e.jsMB>=0?`${e.gpuMB.toFixed(0)}+${e.jsMB.toFixed(0)} MB`:`~${e.gpuMB.toFixed(0)} MB`}isWarning(e){return e.gpuMB>this.gpuThresholdMB*.7||e.jsMB>=0&&e.totalMB>this.totalThresholdMB*.7}}class De{canvas;physics;renderer;camera;loop;energy;hud;roofline;narrative;perf;sound;quality;gyro;cpuPos;cpuVel;readbackBuf;readbackVelBuf;state;device;hasTimestamps=!1;_resizeTimer=0;memGuard=new Ne(150,500);lastMemSnap={gpuMB:0,jsMB:-1,totalMB:0};loadingEl=document.getElementById("loading");loadingText=document.getElementById("loading-text");loadingSub=document.getElementById("loading-sub");constructor(){this.canvas=document.getElementById("canvas"),this.camera=new Me,this.energy=new oe,this.hud=new Pe,this.roofline=new Se,this.narrative=new Te,this.perf=new Ae,this.sound=new Fe,this.quality=new Ue("medium"),this.gyro=new ke(this.camera),this.state=Re(),this.loop=new Q(this._onFrame),this.memGuard.onExceed=e=>this._emergencyStop(e)}async init(){this._setLoading("Requesting GPU adapter…","Checking WebGPU support");let e;try{const t=await K(this.canvas);e=t.ctx,this.device=t.gpu.device,this.hasTimestamps=t.gpu.hasTimestamps,this._setLoading("Compiling shaders…",`GPU: ${t.gpu.hasF16?"float16 ✓":"float32"} | Timestamps: ${t.gpu.hasTimestamps?"✓":"✗"}`),this.renderer=new be(this.device,t.gpu.canvasFormat,e),this._resize(),window.addEventListener("resize",()=>{clearTimeout(this._resizeTimer),this._resizeTimer=window.setTimeout(()=>this._resize(),200)}),this._setLoading("Generating initial conditions…",`N = ${this.state.N.toLocaleString()}`),this._loadScene(this.state.scene),new Ee(this.canvas,this.camera),new Le(this.canvas,this.camera),this._wireUI(),this.quality.onTierChange=s=>{this.state.N=s.N,this._loadScene(this.state.scene)},this._hideLoading()}catch(t){console.error("WebGPU init failed:",t),document.getElementById("loading").classList.add("hidden"),document.getElementById("no-webgpu").classList.remove("hidden");return}this.loop.start()}_setLoading(e,t){this.loadingText.textContent=e,this.loadingSub.textContent=t}_hideLoading(){this.loadingEl.classList.add("hidden")}_loadScene(e){const{N:t,G:s}=this.state,i=ae(e,{N:t,G:s});this.physics&&(this.physics.buffers.positions.destroy(),this.physics.buffers.velocities.destroy(),this.physics.buffers.forces.destroy()),this.readbackBuf?.destroy(),this.readbackVelBuf?.destroy(),this.physics=new ee(this.device,{N:t,G:s,softening:this.state.softening,dt:this.state.dt,useYoshida:this.state.yoshida},this.hasTimestamps),this.physics.upload(i.positions,i.velocities),this.renderer.setBuffers(this.physics.buffers,t),this.renderer.particles.particleScale=this.state.size,this.renderer.config.bloomStrength=this.state.bloom,this.renderer.trails.setDecay(this.state.trails);const n=t*4*4;this.readbackBuf=this.device.createBuffer({size:n,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST}),this.readbackVelBuf=this.device.createBuffer({size:n,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST}),this.cpuPos=new Float32Array(t*4),this.cpuVel=new Float32Array(t*4),this.energy.reset(),this.camera.target.fill(0),this.camera.radius=480,this.state.scene=e,Y(this.state),this.memGuard.setGpuBytes(this._estimateGpuBytes()),this.lastMemSnap=this.memGuard.check()}_resize(){const e=Math.min(window.devicePixelRatio,2);let t=Math.floor(window.innerWidth*e),s=Math.floor(window.innerHeight*e);const i=1920*1200;if(t*s>i){const n=Math.sqrt(i/(t*s));t=Math.floor(t*n),s=Math.floor(s*n)}this.canvas.width=t,this.canvas.height=s,this.renderer.resize(t,s),this.memGuard.setGpuBytes(this._estimateGpuBytes()),this.lastMemSnap=this.memGuard.check()}_lastGpuReadFrame=-999;_onFrame=async(e,t,s)=>{const i=performance.now(),n=this.device.createCommandEncoder();this.physics.encodeStep(n),this.camera.update(e,this.canvas.width/this.canvas.height),this.renderer.encodeFrame(n,this.camera,t),s%180===0&&(n.copyBufferToBuffer(this.physics.buffers.positions,0,this.readbackBuf,0,this.cpuPos.byteLength),n.copyBufferToBuffer(this.physics.buffers.velocities,0,this.readbackVelBuf,0,this.cpuVel.byteLength)),this.device.queue.submit([n.finish()]),this.physics.lastGpuMs,this.hasTimestamps&&s-this._lastGpuReadFrame>10&&(this._lastGpuReadFrame=s,this.physics.readGpuMs().then(r=>{this.perf.recordGpu(r),this.roofline.update({N:this.state.N,gpuMs:r,useYoshida:this.state.yoshida,tileSize:64})})),s%180===0&&this.readbackBuf.mapAsync(GPUMapMode.READ).then(()=>(this.cpuPos.set(new Float32Array(this.readbackBuf.getMappedRange())),this.readbackBuf.unmap(),this.readbackVelBuf.mapAsync(GPUMapMode.READ))).then(()=>{this.cpuVel.set(new Float32Array(this.readbackVelBuf.getMappedRange())),this.readbackVelBuf.unmap();const r=this.energy.computeKE(this.cpuPos,this.cpuVel,this.state.N);this.energy.record(r);let l=0;for(let c=0;c<this.state.N;c++){const h=this.cpuVel[c*4],u=this.cpuVel[c*4+1],d=this.cpuVel[c*4+2];l+=Math.sqrt(h*h+u*u+d*d)}l/=this.state.N,this.sound.update(l,r),s%360===0&&this.narrative.analyse(this.cpuPos,this.cpuVel,this.state.N,this.state.G,s)}).catch(()=>{});const a=performance.now()-i;this.perf.recordFrame(a),this.quality.update(a),s%60===0&&(this.lastMemSnap=this.memGuard.check()),s%10===0&&this.hud.update({fps:this.perf.fps,N:this.state.N,integrator:this.state.yoshida?"Yoshida 4th":"Leapfrog",gpuMs:this.perf.avgGpuMs,energyDrift:this.energy.drift,memLine:this.memGuard.hudLine(this.lastMemSnap),memWarn:this.memGuard.isWarning(this.lastMemSnap)})};_wireUI(){document.querySelectorAll(".scene-btn").forEach(n=>{n.addEventListener("click",()=>{document.querySelectorAll(".scene-btn").forEach(r=>r.classList.remove("active")),n.classList.add("active");const a=n.dataset.scene;this.state.scene=a,this._loadScene(a)})});const e=(n,a,r,l)=>{const c=document.getElementById(n),h=document.getElementById(a);c.addEventListener("input",()=>{const u=parseFloat(c.value);h.textContent=u.toFixed(r),l(u),Y(this.state)})};e("slider-n","val-n",0,n=>{this.state.N=Math.round(n/512)*512,this._loadScene(this.state.scene)}),e("slider-g","val-g",1,n=>{this.state.G=n,this.physics.updateParams({G:n})}),e("slider-soft","val-soft",1,n=>{this.state.softening=n,this.physics.updateParams({softening:n})}),e("slider-dt","val-dt",2,n=>{this.state.dt=n,this.physics.updateParams({dt:n})}),e("slider-size","val-size",1,n=>{this.state.size=n,this.renderer.particles.particleScale=n}),e("slider-bloom","val-bloom",2,n=>{this.state.bloom=n,this.renderer.config.bloomStrength=n}),e("slider-trails","val-trails",2,n=>{this.state.trails=n,this.renderer.trails.setDecay(n)});const t=(n,a)=>{const r=document.getElementById(n);r.addEventListener("change",()=>a(r.checked))};t("toggle-yoshida",n=>{this.state.yoshida=n,this.physics.updateParams({useYoshida:n})}),t("toggle-auto-orbit",n=>{this.camera.autoOrbit=n}),t("toggle-gyro",async n=>{n?await this.gyro.enable()||(document.getElementById("toggle-gyro").checked=!1):this.gyro.disable()}),document.getElementById("btn-reset")?.addEventListener("click",()=>this._loadScene(this.state.scene)),document.getElementById("btn-screenshot")?.addEventListener("click",()=>Ve(this.canvas)),document.getElementById("sound-toggle")?.addEventListener("click",()=>{this.sound.toggle(),document.getElementById("sound-toggle")?.classList.toggle("active",this.sound.isEnabled)});const s=document.getElementById("panel"),i=document.getElementById("panel-toggle");i.addEventListener("click",()=>{s.classList.toggle("collapsed"),i.textContent=s.classList.contains("collapsed")?"›":"‹"}),document.getElementById("panel-header")?.addEventListener("click",()=>{window.innerWidth<=768&&(s.classList.toggle("open"),s.classList.toggle("collapsed",!s.classList.contains("open")))}),document.getElementById("slider-n").value=String(this.state.N),document.getElementById("val-n").textContent=String(this.state.N),document.getElementById("slider-g").value=String(this.state.G),document.getElementById("slider-soft").value=String(this.state.softening),document.getElementById("slider-dt").value=String(this.state.dt),document.getElementById("slider-size").value=String(this.state.size),document.getElementById("slider-bloom").value=String(this.state.bloom),document.getElementById("slider-trails").value=String(this.state.trails),document.getElementById("toggle-yoshida").checked=this.state.yoshida,document.querySelectorAll(".scene-btn").forEach(n=>{n.classList.toggle("active",n.dataset.scene===this.state.scene)})}_estimateGpuBytes(){const e=this.canvas.width,t=this.canvas.height,s=8;let i=e*t*s*4;const n=this.renderer?.config.numBloomLevels??4;let a=e,r=t;for(let c=0;c<n;c++)i+=Math.max(1,a)*Math.max(1,r)*s,a=Math.floor(a/2),r=Math.floor(r/2);const l=this.state?.N??0;return i+=l*16*3,i+=l*16*2,i}_emergencyStop(e){this.loop.stop();const t=document.getElementById("mem-oom-detail");if(t){const s=e.jsMB>=0?` | JS heap: ${e.jsMB.toFixed(0)} MB`:"";t.textContent=`GPU (est.): ${e.gpuMB.toFixed(0)} MB${s} | Total: ${e.totalMB.toFixed(0)} MB | Limit: GPU ${this.memGuard.gpuThresholdMB} MB / Total ${this.memGuard.totalThresholdMB} MB`}document.getElementById("mem-oom").classList.remove("hidden"),console.error("[MemoryGuard] Emergency stop — memory thresholds exceeded:",e)}}const Ce=new De;Ce.init().catch(console.error);
