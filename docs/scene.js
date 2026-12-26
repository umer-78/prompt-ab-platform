// The hero's scene: requests fall from the router into five prompts. A column is as tall as the share of the
// last 500 requests its prompt was given; a green bead is a good answer, a red one a bad answer. A prompt the
// test drops loses its column. Click a column to see that prompt's words.
export default function race(s) {
  const { THREE, live, night, lite, root, tick, label, plain, at, mesh, tilt, pick, colored, fill, ease, rand, BAD, GOOD } = s, phone = innerWidth < 760;
  tilt(phone ? 0.34 : 0.26);
  const names = live.names || [], K = names.length, gap = 1.55, D = 26, ink = new THREE.Color(night ? '#f3e9f6' : '#17111a'), pale = new THREE.Color(night ? '#4a3f4e' : '#d9cfdd'), good = GOOD.clone(), bad = BAD.clone();
  const X = (i) => (i - (K - 1) / 2) * gap, solid = (c, e = night ? 0.35 : 0.12) => ({ color: c, metalness: 0, roughness: 0.55, emissive: c, emissiveIntensity: e });
  root.add(plain(at(mesh(new THREE.BoxGeometry(K * gap + 0.4, 0.08, 1.7), ink, solid(ink, night ? 0.1 : 0)), 0, -0.04, 0)));
  const spout = plain(at(mesh(new THREE.CylinderGeometry(0.34, 0.12, 0.5, 40), ink, solid(ink, night ? 0.1 : 0)), 0, 5.35, 0));
  root.add(spout);
  label('every request', spout, { dy: -30, cls: 'wide' });
  const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), V = new THREE.Vector3(), P = new THREE.Vector3(), c = new THREE.Color();
  const discs = plain(new THREE.InstancedMesh(new THREE.CylinderGeometry(0.5, 0.5, 0.1, lite ? 28 : 56), new THREE.MeshStandardMaterial({ roughness: 0.5 }), K * D));
  discs.frustumCulled = false; discs.castShadow = true;
  discs.setColorAt(0, ink);
  root.add(discs);
  const room = plain(at(mesh(new THREE.BoxGeometry(K * gap, 5.6, 1.4), ink), 0, 2.7, 0));
  room.material.visible = false;
  root.add(room);
  // each prompt keeps the colour it has on the page
  const probe = document.createElement('i');
  document.body.append(probe);
  const own = names.map((_, i) => { probe.style.color = `var(--p${i + 1})`; return new THREE.Color(getComputedStyle(probe).color); });
  probe.remove();
  const cols = names.map((name, i) => {
    const pad = plain(at(mesh(new THREE.CylinderGeometry(0.56, 0.56, 0.06, 48), pale, solid(pale, 0.05)), X(i), 0.05, 0)), top = new THREE.Object3D(), hit = plain(at(mesh(new THREE.CylinderGeometry(0.62, 0.62, 5, 12), ink), X(i), 2.4, 0));
    hit.material.visible = false;
    top.position.set(X(i), 0.4, 0);
    root.add(pad, top, hit);
    pick(hit, () => live.showPrompt?.(i));
    return { pad, top, h: 0, tone: own[i].clone(), tag: label(name, top, { dy: -20 }) };
  });
  const N = 70, beads = colored(N, lite ? 0.3 : 0.34, 1), bp = beads.geometry.attributes.position.array, bc = beads.geometry.attributes.color.array, flying = [];
  beads.userData.loose = true;
  bp.fill(999);
  root.add(beads);
  const r = rand || Math.random;
  tick.push((t, dt) => {
    const sim = live.sim, k = 1 - Math.exp(-dt * 4);
    for (const [arm, ok] of live.falls?.splice(0) || []) if (flying.length < N) flying.push({ arm, ok, u: -r() * 0.25, z: (r() - 0.5) * 0.5, j: (r() - 0.5) * 0.4 });
    cols.forEach((w, i) => {
      const share = sim ? sim.share[i] || 0 : 1 / K, dead = sim && !sim.x.alive[i], won = sim?.x.state !== 'running' && sim?.x.winner === sim?.x.variants[i], want = dead ? 0 : won ? 1 : share;
      w.h += (want - w.h) * k;
      w.tone.lerp(won ? good : dead ? pale : own[i], k);
      const n = w.h * D * 0.92, x = X(i);
      for (let j = 0; j < D; j++) {
        const grow = Math.max(0, Math.min(1, n - j));
        discs.setMatrixAt(i * D + j, M.compose(P.set(x, 0.17 + j * 0.172, 0), Q, V.set(grow ? 0.86 + 0.14 * grow : 0.0001, grow || 0.0001, grow ? 0.86 + 0.14 * grow : 0.0001)));
        discs.setColorAt(i * D + j, c.copy(w.tone));
      }
      w.pad.material.color.lerp(dead ? bad : pale, k);
      w.top.position.y = 0.3 + Math.ceil(n) * 0.172;
      w.tag.text = dead ? `${live.names[i]}: dropped` : won ? `${live.names[i]}: wins` : phone ? `${Math.round(100 * share)}%` : `${live.names[i]} ${Math.round(100 * share)}%`;
      w.tag.cls = dead ? 'bad' : won ? 'big good' : share > 0.4 ? 'big' : '';
      w.tag.on = !phone || !dead;
    });
    discs.instanceMatrix.needsUpdate = discs.instanceColor.needsUpdate = true;
    bp.fill(999);
    for (let i = flying.length - 1; i >= 0; i--) {
      const f = flying[i], x = X(f.arm), land = cols[f.arm].top.position.y;
      f.u += dt * 1.15;
      if (f.u > 1.25) { flying.splice(i, 1); continue; }
      if (f.u < 0) continue;
      const u = Math.min(1, f.u), side = ease(Math.min(1, u * 1.7)), after = Math.max(0, f.u - 1);
      bp[i * 3] = x * side + f.j * u + after * f.j * 3; bp[i * 3 + 1] = 5.1 + (land - 5.1) * u * u + Math.sin(after * 12) * 0.35; bp[i * 3 + 2] = f.z * u + 0.1;
      (u < 0.55 ? ink : f.ok ? good : bad).toArray(bc, i * 3);
    }
    fill(beads);
  });
}
