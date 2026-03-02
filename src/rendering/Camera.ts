// Simple mat4 math for camera — no external deps needed
function mat4Perspective(fovY: number, aspect: number, near: number, far: number): Float32Array {
  const f   = 1 / Math.tan(fovY / 2);
  const nf  = 1 / (near - far);
  const m   = new Float32Array(16);
  m[0]  = f / aspect;
  m[5]  = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}

function mat4LookAt(eye: Float32Array, center: Float32Array, up: Float32Array): Float32Array {
  const fx = center[0] - eye[0], fy = center[1] - eye[1], fz = center[2] - eye[2];
  const fl = Math.sqrt(fx*fx + fy*fy + fz*fz);
  const ffx = fx/fl, ffy = fy/fl, ffz = fz/fl;

  const rx = ffy*up[2] - ffz*up[1], ry = ffz*up[0] - ffx*up[2], rz = ffx*up[1] - ffy*up[0];
  const rl = Math.sqrt(rx*rx + ry*ry + rz*rz);
  const rrx = rx/rl, rry = ry/rl, rrz = rz/rl;

  const ux = rry*ffz - rrz*ffy, uy = rrz*ffx - rrx*ffz, uz = rrx*ffy - rry*ffx;

  const m = new Float32Array(16);
  m[0] = rrx; m[4] = rry; m[8]  = rrz;  m[12] = -(rrx*eye[0] + rry*eye[1] + rrz*eye[2]);
  m[1] = ux;  m[5] = uy;  m[9]  = uz;   m[13] = -(ux*eye[0]  + uy*eye[1]  + uz*eye[2]);
  m[2] = -ffx; m[6] = -ffy; m[10]= -ffz; m[14] = ffx*eye[0]  + ffy*eye[1]  + ffz*eye[2];
  m[15] = 1;
  return m;
}

function mat4Mul(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[i + k * 4] * b[k + j * 4];
      out[i + j * 4] = s;
    }
  }
  return out;
}

function mat4Inverse(m: Float32Array): Float32Array {
  // Full 4x4 inverse using cofactors
  const out = new Float32Array(16);
  const [
    m00,m10,m20,m30,m01,m11,m21,m31,
    m02,m12,m22,m32,m03,m13,m23,m33
  ] = m;
  const b00=m00*m11-m10*m01, b01=m00*m21-m20*m01, b02=m00*m31-m30*m01;
  const b03=m10*m21-m20*m11, b04=m10*m31-m30*m11, b05=m20*m31-m30*m21;
  const b06=m02*m13-m12*m03, b07=m02*m23-m22*m03, b08=m02*m33-m32*m03;
  const b09=m12*m23-m22*m13, b10=m12*m33-m32*m13, b11=m22*m33-m32*m23;
  const det = b00*b11-b01*b10+b02*b09+b03*b08-b04*b07+b05*b06;
  if (Math.abs(det) < 1e-16) return m; // singular
  const inv = 1 / det;
  out[0]=(m11*b11-m21*b10+m31*b09)*inv;  out[1]=(-m10*b11+m20*b10-m30*b09)*inv;
  out[2]=(m13*b05-m23*b04+m33*b03)*inv;  out[3]=(-m12*b05+m22*b04-m32*b03)*inv;
  out[4]=(-m01*b11+m21*b08-m31*b07)*inv; out[5]=(m00*b11-m20*b08+m30*b07)*inv;
  out[6]=(-m03*b05+m23*b02-m33*b01)*inv; out[7]=(m02*b05-m22*b02+m32*b01)*inv;
  out[8]=(m01*b10-m11*b08+m31*b06)*inv;  out[9]=(-m00*b10+m10*b08-m30*b06)*inv;
  out[10]=(m03*b04-m13*b02+m33*b00)*inv; out[11]=(-m02*b04+m12*b02-m32*b00)*inv;
  out[12]=(-m01*b09+m11*b07-m21*b06)*inv;out[13]=(m00*b09-m10*b07+m20*b06)*inv;
  out[14]=(-m03*b03+m13*b01-m23*b00)*inv;out[15]=(m02*b03-m12*b01+m22*b00)*inv;
  return out;
}

export class Camera {
  // Spherical coordinates around target
  theta    = 0;          // azimuth (rad)
  phi      = 0.4;        // elevation (rad)
  radius   = 480;
  target   = new Float32Array([0, 0, 0]);
  autoOrbit = true;
  autoOrbitSpeed = 0.003;

  fovY   = Math.PI / 3;  // 60°
  near   = 1;
  far    = 50000;

  // Gyroscope override
  private _gyroTheta = 0;
  private _gyroPhi   = 0;
  private _useGyro   = false;

  // Output matrices — updated every frame
  proj:     Float32Array = new Float32Array(16);
  view:     Float32Array = new Float32Array(16);
  projView: Float32Array = new Float32Array(16);
  invProjView: Float32Array = new Float32Array(16);
  eye:      Float32Array = new Float32Array(3);

  update(dt: number, aspect: number) {
    if (this.autoOrbit && !this._useGyro) {
      this.theta += this.autoOrbitSpeed * dt * 60; // frame-rate independent
    }

    const t = this._useGyro ? this.theta + this._gyroTheta : this.theta;
    const p = this._useGyro ? this._gyroPhi : this.phi;

    const cosPhi = Math.cos(p), sinPhi = Math.sin(p);
    const cosTheta = Math.cos(t), sinTheta = Math.sin(t);

    this.eye[0] = this.target[0] + this.radius * cosPhi * sinTheta;
    this.eye[1] = this.target[1] + this.radius * sinPhi;
    this.eye[2] = this.target[2] + this.radius * cosPhi * cosTheta;

    const up = new Float32Array([0, 1, 0]);
    this.proj     = mat4Perspective(this.fovY, aspect, this.near, this.far);
    this.view     = mat4LookAt(this.eye, this.target, up);
    this.projView = mat4Mul(this.proj, this.view);
    this.invProjView = mat4Inverse(this.projView);
  }

  /** Apply mouse drag delta in pixels. */
  drag(dx: number, dy: number) {
    this.theta -= dx * 0.005;
    this.phi    = Math.max(-Math.PI / 2 + 0.05, Math.min(Math.PI / 2 - 0.05, this.phi + dy * 0.005));
  }

  scroll(delta: number) {
    this.radius = Math.max(50, Math.min(5000, this.radius * (1 + delta * 0.001)));
  }

  setGyro(alpha: number, beta: number, _gamma: number) {
    this._gyroTheta = alpha * (Math.PI / 180);
    this._gyroPhi   = beta  * (Math.PI / 180) * 0.3;
    this._useGyro   = true;
  }

  disableGyro() { this._useGyro = false; }

  /** Smoothly fly camera to focus on a world-space point. */
  focusOn(point: [number, number, number], duration = 2) {
    // Simple immediate target set (could be animated with easing)
    this.target.set(point);
    void duration; // future: animate
  }
}
