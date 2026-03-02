import { SceneName } from '../physics/InitialConditions.ts';

export interface SimState {
  scene:      SceneName;
  N:          number;
  G:          number;
  softening:  number;
  dt:         number;
  yoshida:    boolean;
  bloom:      number;
  trails:     number;
  size:       number;
}

const DEFAULTS: SimState = {
  scene: 'galaxy', N: 100, G: 1.0, softening: 2.0, dt: 0.10,
  yoshida: true, bloom: 0.95, trails: 0.97, size: 3.0,
};

export function encodeState(state: SimState): string {
  const p = new URLSearchParams({
    s:  state.scene,
    n:  String(state.N),
    g:  String(state.G),
    sf: String(state.softening),
    dt: String(state.dt),
    y:  state.yoshida ? '1' : '0',
    b:  String(state.bloom),
    tr: String(state.trails),
    sz: String(state.size),
  });
  return '#' + p.toString();
}

export function decodeState(hash: string): SimState {
  const p   = new URLSearchParams(hash.replace(/^#/, ''));
  const get = (key: string, def: string) => p.get(key) ?? def;
  return {
    scene:     (get('s', DEFAULTS.scene) as SceneName),
    N:         Math.max(10, Math.min(16384, parseInt(get('n', String(DEFAULTS.N)))  || DEFAULTS.N)),
    G:         parseFloat(get('g',  String(DEFAULTS.G)))  || DEFAULTS.G,
    softening: parseFloat(get('sf', String(DEFAULTS.softening))) || DEFAULTS.softening,
    dt:        parseFloat(get('dt', String(DEFAULTS.dt))) || DEFAULTS.dt,
    yoshida:   get('y', '1') === '1',
    bloom:     parseFloat(get('b',  String(DEFAULTS.bloom))) || DEFAULTS.bloom,
    trails:    parseFloat(get('tr', String(DEFAULTS.trails))) || DEFAULTS.trails,
    size:      parseFloat(get('sz', String(DEFAULTS.size))) || DEFAULTS.size,
  };
}

export function loadStateFromURL(): SimState {
  return decodeState(window.location.hash);
}

export function saveStateToURL(state: SimState) {
  history.replaceState(null, '', encodeState(state));
}

export { DEFAULTS };
