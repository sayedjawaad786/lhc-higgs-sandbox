import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';

import {
  BEAM_PIPE_RADIUS,
  CALORIMETER_RADIUS,
  DETECTOR_HALF_LENGTH,
  generateHelixPoints,
  INNER_TRACKER_RADIUS,
  MUON_CHAMBER_RADIUS,
} from '../physics/helix.ts';
import type { CollisionEventV1, PdgId } from '../types/event.ts';

export type DetectorLayerKey = 'beamPipe' | 'tracker' | 'calorimeter' | 'muon';
export type CameraPreset = 'perspective' | 'endcap' | 'side';

export interface DetectorSceneCallbacks {
  onSelectionChange: (selectedTrackIds: number[]) => void;
  onTrackHover?: (trackId: number | null) => void;
}

interface TrackVisual {
  trackId: number;
  pdgId: PdgId;
  baseColor: THREE.Color;
  tubeGeometry: THREE.TubeGeometry;
  tubeMaterial: THREE.MeshStandardMaterial;
  tubeMesh: THREE.Mesh;
  haloGeometry: THREE.TubeGeometry;
  haloMaterial: THREE.MeshBasicMaterial;
  haloMesh: THREE.Mesh;
  pickMesh: THREE.Mesh;
  totalIndices: number;
  depositMesh: THREE.Mesh | null;
  depositMaterial: THREE.MeshStandardMaterial | null;
  hitMarkerMesh: THREE.Mesh | null;
  hitMarkerMaterial: THREE.MeshBasicMaterial | null;
}

const COLOR_BG = 0x060a10;
const COLOR_ELECTRON = 0x00f5a0;
const COLOR_MUON = 0xff3366;
const COLOR_SELECTED = 0xffd166;
const COLOR_TRACKER = 0x38bdf8;
const COLOR_CALORIMETER = 0x00c888;
const COLOR_MUON_CHAMBER = 0xd9385f;
const COLOR_BEAM = 0xcbd5e1;

const UP_Y = new THREE.Vector3(0, 1, 0);
const ORIGIN = new THREE.Vector3(0, 0, 0);

const CAMERA_PRESETS: Record<CameraPreset, THREE.Vector3> = {
  perspective: new THREE.Vector3(17.0, 11.2, 21.0),
  endcap: new THREE.Vector3(0, 0, 26.0),
  side: new THREE.Vector3(26.0, 0, 0),
};

function disposeObjectMaterials(material: THREE.Material | THREE.Material[]): void {
  if (Array.isArray(material)) {
    for (const item of material) {
      item.dispose();
    }
    return;
  }
  material.dispose();
}

function disposeGroupContents(group: THREE.Group): void {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();

  group.traverse((object: THREE.Object3D) => {
    if (
      object instanceof THREE.Mesh ||
      object instanceof THREE.Line ||
      object instanceof THREE.LineSegments ||
      object instanceof THREE.Points
    ) {
      if (object.geometry instanceof THREE.BufferGeometry) {
        geometries.add(object.geometry);
      }
      if (Array.isArray(object.material)) {
        for (const mat of object.material) {
          materials.add(mat);
        }
      } else if (object.material instanceof THREE.Material) {
        materials.add(object.material);
      }
    }
  });

  for (const geometry of geometries) {
    geometry.dispose();
  }
  for (const material of materials) {
    disposeObjectMaterials(material);
  }
  group.clear();
}

function createCircleRing(
  radius: number,
  segments: number,
  z: number,
  material: THREE.LineBasicMaterial,
  thetaOffset = 0,
): THREE.LineLoop {
  const points: THREE.Vector3[] = [];
  for (let i = 0; i < segments; i += 1) {
    const angle = (i / segments) * Math.PI * 2 + thetaOffset;
    points.push(new THREE.Vector3(Math.cos(angle) * radius, Math.sin(angle) * radius, z));
  }
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  return new THREE.LineLoop(geometry, material);
}

function createBarrelStaves(
  radius: number,
  segments: number,
  halfLength: number,
  material: THREE.LineBasicMaterial,
  thetaOffset = 0,
): THREE.LineSegments {
  const positions: number[] = [];
  for (let i = 0; i < segments; i += 1) {
    const angle = (i / segments) * Math.PI * 2 + thetaOffset;
    const x = Math.cos(angle) * radius;
    const y = Math.sin(angle) * radius;
    positions.push(x, y, -halfLength, x, y, halfLength);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  return new THREE.LineSegments(geometry, material);
}

export class DetectorScene {
  private readonly container: HTMLElement;
  private readonly callbacks: DetectorSceneCallbacks;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly composer: EffectComposer;
  private readonly bloomPass: UnrealBloomPass;
  private readonly resizeObserver: ResizeObserver;

  private readonly detectorLayers: Record<DetectorLayerKey, THREE.Group>;
  private readonly eventGroup: THREE.Group;
  private readonly raycaster: THREE.Raycaster;
  private readonly pointerNdc: THREE.Vector2;
  private readonly pickMeshes: THREE.Object3D[];
  private readonly pickMeshToTrackId: Map<THREE.Object3D, number>;
  private readonly trackVisuals: TrackVisual[];
  private readonly selectedTrackIds: Set<number>;

  private hoveredTrackId: number | null = null;
  private progress = 1;
  private animationFrameId: number | null = null;
  private pointerDownPos: { x: number; y: number } | null = null;
  private cameraTargetPos: THREE.Vector3 | null = null;
  private vertexGlowMesh: THREE.Mesh | null = null;
  private startTimeMs = performance.now();
  private lastFrameMs = performance.now();
  private disposed = false;

  constructor(container: HTMLElement, callbacks: DetectorSceneCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(COLOR_BG);
    this.scene.fog = new THREE.FogExp2(COLOR_BG, 0.011);

    this.camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 140);
    this.camera.position.copy(CAMERA_PRESETS.perspective);
    this.camera.up.set(0, 1, 0);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.setClearColor(COLOR_BG, 1);
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.copy(ORIGIN);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.minDistance = 4.5;
    this.controls.maxDistance = 52;
    this.controls.addEventListener('start', this.handleControlStart);

    // Subtle balanced instrument lighting.
    const ambientLight = new THREE.AmbientLight(0xb8d4f0, 0.55);
    const keyLight = new THREE.DirectionalLight(0xe2f1ff, 0.85);
    keyLight.position.set(14, 18, 22);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.35);
    rimLight.position.set(-16, -8, -14);
    this.scene.add(ambientLight, keyLight, rimLight);

    // Subtle bloom post-processing stack.
    this.composer = new EffectComposer(this.renderer);
    const renderPass = new RenderPass(this.scene, this.camera);
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(width, height), 0.34, 0.42, 0.28);
    const outputPass = new OutputPass();
    this.composer.addPass(renderPass);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(outputPass);

    this.detectorLayers = {
      beamPipe: this.buildBeamPipeLayer(),
      tracker: this.buildInnerTrackerLayer(),
      calorimeter: this.buildCalorimeterLayer(),
      muon: this.buildMuonChamberLayer(),
    };
    this.scene.add(
      this.detectorLayers.beamPipe,
      this.detectorLayers.tracker,
      this.detectorLayers.calorimeter,
      this.detectorLayers.muon,
    );

    this.eventGroup = new THREE.Group();
    this.eventGroup.name = 'collision-event-tracks';
    this.scene.add(this.eventGroup);

    this.raycaster = new THREE.Raycaster();
    this.pointerNdc = new THREE.Vector2();
    this.pickMeshes = [];
    this.pickMeshToTrackId = new Map<THREE.Object3D, number>();
    this.trackVisuals = [];
    this.selectedTrackIds = new Set<number>();

    const dom = this.renderer.domElement;
    dom.addEventListener('pointerdown', this.handlePointerDown);
    dom.addEventListener('pointermove', this.handlePointerMove);
    dom.addEventListener('pointerup', this.handlePointerUp);
    dom.addEventListener('pointerleave', this.handlePointerLeave);

    this.resizeObserver = new ResizeObserver(this.handleResize);
    this.resizeObserver.observe(this.container);

    this.startTimeMs = performance.now();
    this.lastFrameMs = this.startTimeMs;
    this.startRenderLoop();
  }

  private buildBeamPipeLayer(): THREE.Group {
    const group = new THREE.Group();
    group.name = 'layer-beam-pipe';

    const pipeGeometry = new THREE.CylinderGeometry(
      BEAM_PIPE_RADIUS,
      BEAM_PIPE_RADIUS,
      24,
      16,
      1,
      true,
    );
    pipeGeometry.rotateX(Math.PI / 2);
    const pipeMaterial = new THREE.MeshBasicMaterial({
      color: COLOR_BEAM,
      wireframe: true,
      transparent: true,
      opacity: 0.18,
      depthWrite: false,
    });
    group.add(new THREE.Mesh(pipeGeometry, pipeMaterial));

    const beamAxisGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, -13),
      new THREE.Vector3(0, 0, 13),
    ]);
    const beamAxisMat = new THREE.LineBasicMaterial({
      color: 0xe2e8f0,
      transparent: true,
      opacity: 0.42,
    });
    group.add(new THREE.Line(beamAxisGeo, beamAxisMat));

    // Faint origin crosshair rings along X and Y planes for reference.
    const refAxisMat = new THREE.LineBasicMaterial({
      color: 0x64748b,
      transparent: true,
      opacity: 0.22,
    });
    const xAxisGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-1.4, 0, 0),
      new THREE.Vector3(1.4, 0, 0),
    ]);
    const yAxisGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, -1.4, 0),
      new THREE.Vector3(0, 1.4, 0),
    ]);
    group.add(new THREE.Line(xAxisGeo, refAxisMat), new THREE.Line(yAxisGeo, refAxisMat));

    return group;
  }

  private buildInnerTrackerLayer(): THREE.Group {
    const group = new THREE.Group();
    group.name = 'layer-inner-tracker';
    const halfLen = 5.4;

    const wireMat = new THREE.LineBasicMaterial({
      color: COLOR_TRACKER,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
    const softMat = new THREE.LineBasicMaterial({
      color: COLOR_TRACKER,
      transparent: true,
      opacity: 0.11,
      depthWrite: false,
    });

    // Outer silicon tracker wireframe barrel (r = 2.5).
    const zStops = [-halfLen, -2.7, 0, 2.7, halfLen];
    for (const z of zStops) {
      group.add(createCircleRing(INNER_TRACKER_RADIUS, 40, z, z === 0 || Math.abs(z) === halfLen ? wireMat : softMat));
    }
    group.add(createBarrelStaves(INNER_TRACKER_RADIUS, 12, halfLen, softMat));

    // Faint pixel barrel reference ring (r = 1.25).
    group.add(createCircleRing(1.25, 32, -2.6, softMat));
    group.add(createCircleRing(1.25, 32, 2.6, softMat));

    // Subtle translucent shell skin.
    const shellGeo = new THREE.CylinderGeometry(
      INNER_TRACKER_RADIUS,
      INNER_TRACKER_RADIUS,
      halfLen * 2,
      36,
      1,
      true,
    );
    shellGeo.rotateX(Math.PI / 2);
    const shellMat = new THREE.MeshBasicMaterial({
      color: COLOR_TRACKER,
      transparent: true,
      opacity: 0.03,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    group.add(new THREE.Mesh(shellGeo, shellMat));

    return group;
  }

  private buildCalorimeterLayer(): THREE.Group {
    const group = new THREE.Group();
    group.name = 'layer-calorimeter';
    const halfLen = 6.8;

    const ringMat = new THREE.LineBasicMaterial({
      color: COLOR_CALORIMETER,
      transparent: true,
      opacity: 0.2,
      depthWrite: false,
    });
    const staveMat = new THREE.LineBasicMaterial({
      color: COLOR_CALORIMETER,
      transparent: true,
      opacity: 0.085,
      depthWrite: false,
    });

    const zRings = [-halfLen, -4.5, -2.2, 0, 2.2, 4.5, halfLen];
    for (const z of zRings) {
      const mat = Math.abs(z) === halfLen || z === 0 ? ringMat : staveMat;
      group.add(createCircleRing(CALORIMETER_RADIUS, 48, z, mat));
    }
    group.add(createBarrelStaves(CALORIMETER_RADIUS, 16, halfLen, staveMat));

    return group;
  }

  private buildMuonChamberLayer(): THREE.Group {
    const group = new THREE.Group();
    group.name = 'layer-muon-chambers';
    const halfLen = 9.8;
    const octOffset = Math.PI / 8;

    const strongMat = new THREE.LineBasicMaterial({
      color: COLOR_MUON_CHAMBER,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
    const faintMat = new THREE.LineBasicMaterial({
      color: COLOR_MUON_CHAMBER,
      transparent: true,
      opacity: 0.1,
      depthWrite: false,
    });

    // Segmented crimson octagonal wireframe bays at r = 8.5.
    const zBays = [-halfLen, -6.5, -3.25, 0, 3.25, 6.5, halfLen];
    for (const z of zBays) {
      const mat = Math.abs(z) === halfLen || z === 0 ? strongMat : faintMat;
      group.add(createCircleRing(MUON_CHAMBER_RADIUS, 8, z, mat, octOffset));
    }
    group.add(createBarrelStaves(MUON_CHAMBER_RADIUS, 8, halfLen, faintMat, octOffset));

    // Faint end-cap octagonal reference ring at +/- DETECTOR_HALF_LENGTH.
    group.add(createCircleRing(MUON_CHAMBER_RADIUS * 0.92, 8, -DETECTOR_HALF_LENGTH, faintMat, octOffset));
    group.add(createCircleRing(MUON_CHAMBER_RADIUS * 0.92, 8, DETECTOR_HALF_LENGTH, faintMat, octOffset));

    return group;
  }

  public setLayerVisibility(layer: DetectorLayerKey, visible: boolean): void {
    this.detectorLayers[layer].visible = visible;
  }

  public setCameraPreset(preset: CameraPreset): void {
    this.cameraTargetPos = CAMERA_PRESETS[preset].clone();
  }

  public disposeEventTracks(): void {
    disposeGroupContents(this.eventGroup);
    this.pickMeshes.length = 0;
    this.pickMeshToTrackId.clear();
    this.trackVisuals.length = 0;
    this.hoveredTrackId = null;
    this.vertexGlowMesh = null;
  }

  public loadEvent(event: CollisionEventV1): void {
    this.disposeEventTracks();
    this.selectedTrackIds.clear();

    // Primary interaction vertex spark at (0, 0, 0).
    const vertexGeo = new THREE.SphereGeometry(0.14, 16, 16);
    const vertexMat = new THREE.MeshBasicMaterial({
      color: 0xe2f4ff,
      transparent: true,
      opacity: 0.92,
    });
    const vertexMesh = new THREE.Mesh(vertexGeo, vertexMat);
    vertexMesh.position.copy(ORIGIN);
    this.eventGroup.add(vertexMesh);
    this.vertexGlowMesh = vertexMesh;

    for (const track of event.tracks) {
      const helix = generateHelixPoints(track, 96);
      const curve = new THREE.CatmullRomCurve3(helix.points);
      const baseHex = track.pdg_id === 11 ? COLOR_ELECTRON : COLOR_MUON;
      const baseColor = new THREE.Color(baseHex);

      // Main visible track tube.
      const tubeGeometry = new THREE.TubeGeometry(curve, 96, 0.056, 8, false);
      const tubeMaterial = new THREE.MeshStandardMaterial({
        color: baseColor,
        emissive: baseColor,
        emissiveIntensity: 0.95,
        roughness: 0.25,
        metalness: 0.1,
      });
      const tubeMesh = new THREE.Mesh(tubeGeometry, tubeMaterial);
      this.eventGroup.add(tubeMesh);

      // Selection/hover highlight halo tube.
      const haloGeometry = new THREE.TubeGeometry(curve, 96, 0.125, 8, false);
      const haloMaterial = new THREE.MeshBasicMaterial({
        color: COLOR_SELECTED,
        transparent: true,
        opacity: 0.28,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const haloMesh = new THREE.Mesh(haloGeometry, haloMaterial);
      haloMesh.visible = false;
      this.eventGroup.add(haloMesh);

      // Forgiving invisible raycast pick mesh.
      const pickGeometry = new THREE.TubeGeometry(curve, 48, 0.34, 6, false);
      const pickMaterial = new THREE.MeshBasicMaterial({
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const pickMesh = new THREE.Mesh(pickGeometry, pickMaterial);
      this.eventGroup.add(pickMesh);
      this.pickMeshes.push(pickMesh);
      this.pickMeshToTrackId.set(pickMesh, track.track_id);

      const totalIndices = tubeGeometry.index ? tubeGeometry.index.count : 0;

      // Radial calorimeter deposit tower for electrons (pdg_id === 11).
      let depositMesh: THREE.Mesh | null = null;
      let depositMaterial: THREE.MeshStandardMaterial | null = null;
      if (track.pdg_id === 11) {
        const towerHeight = Math.min(2.6, Math.max(0.45, track.energy_gev / 30));
        const towerGeo = new THREE.BoxGeometry(0.32, towerHeight, 0.32);
        towerGeo.translate(0, towerHeight / 2, 0);
        depositMaterial = new THREE.MeshStandardMaterial({
          color: baseColor,
          emissive: baseColor,
          emissiveIntensity: 0.85,
          transparent: true,
          opacity: 0.78,
          roughness: 0.2,
          metalness: 0.15,
        });
        depositMesh = new THREE.Mesh(towerGeo, depositMaterial);
        depositMesh.position.copy(helix.endPoint);

        const radialDir = new THREE.Vector3(helix.endPoint.x, helix.endPoint.y, 0);
        if (radialDir.lengthSq() > 1e-8) {
          radialDir.normalize();
          depositMesh.quaternion.setFromUnitVectors(UP_Y, radialDir);
        }
        depositMesh.visible = false;
        this.eventGroup.add(depositMesh);
      }

      // Outer muon chamber hit diamond spark for muons (pdg_id === 13).
      let hitMarkerMesh: THREE.Mesh | null = null;
      let hitMarkerMaterial: THREE.MeshBasicMaterial | null = null;
      if (track.pdg_id === 13) {
        const hitGeo = new THREE.OctahedronGeometry(0.22, 0);
        hitMarkerMaterial = new THREE.MeshBasicMaterial({
          color: baseColor,
          transparent: true,
          opacity: 0.9,
        });
        hitMarkerMesh = new THREE.Mesh(hitGeo, hitMarkerMaterial);
        hitMarkerMesh.position.copy(helix.endPoint);
        hitMarkerMesh.visible = false;
        this.eventGroup.add(hitMarkerMesh);
      }

      this.trackVisuals.push({
        trackId: track.track_id,
        pdgId: track.pdg_id,
        baseColor,
        tubeGeometry,
        tubeMaterial,
        tubeMesh,
        haloGeometry,
        haloMaterial,
        haloMesh,
        pickMesh,
        totalIndices,
        depositMesh,
        depositMaterial,
        hitMarkerMesh,
        hitMarkerMaterial,
      });
    }

    this.applyTrackStyles();
    this.setProgress(this.progress);
  }

  public setProgress(t: number): void {
    const clampedT = Math.max(0, Math.min(1, t));
    this.progress = clampedT;

    const depositVisible = clampedT >= 0.92;
    const depositScale = depositVisible ? Math.min(1, (clampedT - 0.92) / 0.08) : 0.001;
    const clampedDepositScale = Math.max(0.001, depositScale);

    for (const visual of this.trackVisuals) {
      const drawCount = Math.floor((visual.totalIndices * clampedT) / 3) * 3;
      visual.tubeGeometry.setDrawRange(0, drawCount);
      visual.haloGeometry.setDrawRange(0, drawCount);

      if (visual.depositMesh !== null) {
        visual.depositMesh.visible = depositVisible;
        visual.depositMesh.scale.set(1, clampedDepositScale, 1);
      }
      if (visual.hitMarkerMesh !== null) {
        visual.hitMarkerMesh.visible = depositVisible;
        visual.hitMarkerMesh.scale.setScalar(clampedDepositScale);
      }
    }
  }

  public setSelectedTrackIds(trackIds: ReadonlySet<number> | readonly number[]): void {
    this.selectedTrackIds.clear();
    for (const id of trackIds) {
      this.selectedTrackIds.add(id);
    }
    this.applyTrackStyles();
  }

  private applyTrackStyles(): void {
    const hasSelection = this.selectedTrackIds.size > 0;

    for (const visual of this.trackVisuals) {
      const isSelected = this.selectedTrackIds.has(visual.trackId);
      const isHovered = this.hoveredTrackId === visual.trackId;
      const targetHex = isSelected ? COLOR_SELECTED : visual.baseColor.getHex();

      visual.tubeMaterial.color.setHex(targetHex);
      visual.tubeMaterial.emissive.setHex(targetHex);
      visual.tubeMaterial.emissiveIntensity = isSelected
        ? 1.55
        : isHovered
          ? 1.35
          : hasSelection
            ? 0.52
            : 0.95;

      visual.haloMesh.visible = isSelected || isHovered;
      visual.haloMaterial.color.setHex(isSelected ? COLOR_SELECTED : visual.baseColor.getHex());
      visual.haloMaterial.opacity = isSelected ? 0.36 : 0.2;

      if (visual.depositMaterial !== null) {
        visual.depositMaterial.color.setHex(targetHex);
        visual.depositMaterial.emissive.setHex(targetHex);
        visual.depositMaterial.emissiveIntensity = isSelected ? 1.35 : isHovered ? 1.1 : 0.82;
      }
      if (visual.hitMarkerMaterial !== null) {
        visual.hitMarkerMaterial.color.setHex(targetHex);
      }
    }
  }

  private pickTrackAtClientPoint(clientX: number, clientY: number): number | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return null;
    }
    this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);

    const hits = this.raycaster.intersectObjects(this.pickMeshes, false);
    if (hits.length === 0) {
      return null;
    }
    return this.pickMeshToTrackId.get(hits[0].object) ?? null;
  }

  private readonly handleControlStart = (): void => {
    this.cameraTargetPos = null;
  };

  private readonly handlePointerDown = (event: PointerEvent): void => {
    if (event.button !== 0) {
      return;
    }
    this.pointerDownPos = { x: event.clientX, y: event.clientY };
  };

  private readonly handlePointerMove = (event: PointerEvent): void => {
    const pickedTrackId = this.pickTrackAtClientPoint(event.clientX, event.clientY);
    if (pickedTrackId !== this.hoveredTrackId) {
      this.hoveredTrackId = pickedTrackId;
      this.renderer.domElement.style.cursor = pickedTrackId !== null ? 'pointer' : 'grab';
      this.applyTrackStyles();
      this.callbacks.onTrackHover?.(pickedTrackId);
    }
  };

  private readonly handlePointerUp = (event: PointerEvent): void => {
    if (event.button !== 0 || this.pointerDownPos === null) {
      return;
    }
    const distance = Math.hypot(
      event.clientX - this.pointerDownPos.x,
      event.clientY - this.pointerDownPos.y,
    );
    this.pointerDownPos = null;
    if (distance > 5) {
      return;
    }

    const pickedTrackId = this.pickTrackAtClientPoint(event.clientX, event.clientY);
    if (pickedTrackId === null) {
      return;
    }

    if (this.selectedTrackIds.has(pickedTrackId)) {
      this.selectedTrackIds.delete(pickedTrackId);
    } else {
      this.selectedTrackIds.add(pickedTrackId);
    }
    this.applyTrackStyles();
    this.callbacks.onSelectionChange(Array.from(this.selectedTrackIds).sort((a, b) => a - b));
  };

  private readonly handlePointerLeave = (): void => {
    if (this.hoveredTrackId !== null) {
      this.hoveredTrackId = null;
      this.renderer.domElement.style.cursor = 'grab';
      this.applyTrackStyles();
      this.callbacks.onTrackHover?.(null);
    }
  };

  private readonly handleResize = (): void => {
    if (this.disposed) {
      return;
    }
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.composer.setSize(width, height);
    this.bloomPass.setSize(width, height);
  };

  private startRenderLoop(): void {
    const animate = (): void => {
      if (this.disposed) {
        return;
      }
      this.animationFrameId = window.requestAnimationFrame(animate);

      const nowMs = performance.now();
      const dt = Math.min((nowMs - this.lastFrameMs) / 1000, 0.05);
      const elapsed = (nowMs - this.startTimeMs) / 1000;
      this.lastFrameMs = nowMs;

      if (this.cameraTargetPos !== null) {
        const lerpAlpha = 1 - Math.exp(-dt * 7.5);
        this.camera.position.lerp(this.cameraTargetPos, lerpAlpha);
        this.controls.target.lerp(ORIGIN, lerpAlpha);
        if (this.camera.position.distanceTo(this.cameraTargetPos) < 0.04) {
          this.camera.position.copy(this.cameraTargetPos);
          this.controls.target.copy(ORIGIN);
          this.cameraTargetPos = null;
        }
      }

      if (this.vertexGlowMesh !== null) {
        const pulse = 1 + Math.sin(elapsed * 4.2) * 0.14;
        this.vertexGlowMesh.scale.setScalar(pulse);
      }

      this.controls.update();
      this.composer.render();
    };
    this.animationFrameId = window.requestAnimationFrame(animate);
  }

  public dispose(): void {
    this.disposed = true;
    if (this.animationFrameId !== null) {
      window.cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }

    this.resizeObserver.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener('pointerdown', this.handlePointerDown);
    dom.removeEventListener('pointermove', this.handlePointerMove);
    dom.removeEventListener('pointerup', this.handlePointerUp);
    dom.removeEventListener('pointerleave', this.handlePointerLeave);

    this.controls.removeEventListener('start', this.handleControlStart);
    this.controls.dispose();

    this.disposeEventTracks();
    disposeGroupContents(this.detectorLayers.beamPipe);
    disposeGroupContents(this.detectorLayers.tracker);
    disposeGroupContents(this.detectorLayers.calorimeter);
    disposeGroupContents(this.detectorLayers.muon);

    this.composer.dispose();
    this.renderer.dispose();
    if (dom.parentElement === this.container) {
      this.container.removeChild(dom);
    }
  }
}
