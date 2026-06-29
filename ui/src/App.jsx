import React, { useState, useEffect, useRef, useMemo, Suspense } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Environment, Grid, Line, Html } from '@react-three/drei';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader';
import { useLoader } from '@react-three/fiber';
import * as THREE from 'three';
import { Box, Eye, Layers, Target, ArrowDown, BarChart3 } from 'lucide-react';
import './index.css';

const COLORS = [
  '#3b82f6', '#10b981', '#f43f5e', '#f59e0b', '#8b5cf6',
  '#06b6d4', '#ec4899', '#14b8a6', '#f97316', '#6366f1',
];

// ── PLY Model ────────────────────────────────────────────────────────────

function ModelInner({ url, poseFlat, color, wireframe = false, opacity = 1.0, useVertexColors = true }) {
  const rawGeometry = useLoader(PLYLoader, url);
  const meshRef = useRef();

  const geometry = useMemo(() => {
    if (!rawGeometry) return null;
    const g = rawGeometry.clone();
    if (g.attributes.position?.count > 0) g.computeVertexNormals();
    return g;
  }, [rawGeometry]);

  const hasVertexColors = geometry?.attributes?.color != null;

  useEffect(() => {
    if (meshRef.current && poseFlat) {
      const mat = new THREE.Matrix4().set(...poseFlat);
      meshRef.current.matrixAutoUpdate = false;
      meshRef.current.matrix.copy(mat);
    }
  }, [poseFlat]);

  if (!geometry || !geometry.attributes.position || geometry.attributes.position.count === 0) {
    return null;
  }

  return (
    <mesh ref={meshRef} geometry={geometry}>
      <meshStandardMaterial
        vertexColors={hasVertexColors && useVertexColors}
        color={hasVertexColors && useVertexColors ? '#ffffff' : color}
        side={THREE.DoubleSide}
        roughness={0.5}
        metalness={0.1}
        wireframe={wireframe}
        transparent={opacity < 1}
        opacity={opacity}
      />
    </mesh>
  );
}

class ModelErrorBoundary extends React.Component {
  constructor(props) { super(props); this.state = { hasError: false }; }
  static getDerivedStateFromError() { return { hasError: true }; }
  render() { return this.state.hasError ? null : this.props.children; }
}

function Model(props) {
  return (
    <ModelErrorBoundary>
      <Suspense fallback={null}>
        <ModelInner {...props} />
      </Suspense>
    </ModelErrorBoundary>
  );
}

// ── OBB wireframe box ────────────────────────────────────────────────────

function OBBBox({ center, extent, axes, color }) {
  const ref = useRef();

  useEffect(() => {
    if (!ref.current || !center || !extent || !axes) return;
    const c = new THREE.Vector3(...center);
    const e = extent.map(v => v);
    const R = new THREE.Matrix4().set(
      axes[0][0], axes[1][0], axes[2][0], 0,
      axes[0][1], axes[1][1], axes[2][1], 0,
      axes[0][2], axes[1][2], axes[2][2], 0,
      0, 0, 0, 1,
    );
    ref.current.position.copy(c);
    ref.current.setRotationFromMatrix(R);
    ref.current.scale.set(e[0], e[1], e[2]);
  }, [center, extent, axes]);

  return (
    <mesh ref={ref}>
      <boxGeometry args={[1, 1, 1]} />
      <meshBasicMaterial color={color} wireframe transparent opacity={0.6} />
    </mesh>
  );
}

// ── Pose graph edge line ─────────────────────────────────────────────────

function PoseEdge({ from, to, type }) {
  const color = type === 'contact' ? '#ef4444' : type === 'proximity' ? '#f59e0b' : '#64748b';
  const lineWidth = type === 'contact' ? 2.5 : type === 'proximity' ? 1.5 : 0.8;
  return <Line points={[from, to]} color={color} lineWidth={lineWidth} />;
}

// ── Camera frustum ───────────────────────────────────────────────────────

function CameraFrustum({ position, color = '#22c55e', scale = 0.08 }) {
  const s = scale;
  const points = [
    [0, 0, 0], [-s, -s * 0.75, s * 1.5],
    [0, 0, 0], [s, -s * 0.75, s * 1.5],
    [0, 0, 0], [s, s * 0.75, s * 1.5],
    [0, 0, 0], [-s, s * 0.75, s * 1.5],
    [-s, -s * 0.75, s * 1.5], [s, -s * 0.75, s * 1.5],
    [s, -s * 0.75, s * 1.5], [s, s * 0.75, s * 1.5],
    [s, s * 0.75, s * 1.5], [-s, s * 0.75, s * 1.5],
    [-s, s * 0.75, s * 1.5], [-s, -s * 0.75, s * 1.5],
  ];

  return (
    <group position={position}>
      {Array.from({ length: 8 }, (_, i) => (
        <Line
          key={i}
          points={[points[i * 2], points[i * 2 + 1]]}
          color={color}
          lineWidth={1.5}
        />
      ))}
    </group>
  );
}

// ── Grasp indicator arrows ───────────────────────────────────────────────

function GraspArrow({ position, direction, color = '#22c55e', length = 0.08 }) {
  const dir = new THREE.Vector3(...direction).normalize();
  const end = new THREE.Vector3(...position).add(dir.clone().multiplyScalar(length));
  return <Line points={[position, [end.x, end.y, end.z]]} color={color} lineWidth={2} />;
}

// ── Scene: Object Inventory (individual objects) ─────────────────────────

function InventoryScene({ models, worldModel, showOBB, showGrasp }) {
  const objs = models.filter(m => m.data?.label !== 'background');
  const spacing = 2.5;

  return (
    <Canvas camera={{ position: [0, 2, 5], fov: 45 }}>
      <ambientLight intensity={0.8} />
      <directionalLight position={[5, 10, 5]} intensity={1.5} castShadow />
      <pointLight position={[-5, 5, -5]} intensity={0.5} />

      <Suspense fallback={null}>
        {objs.map((m, i) => {
          const objData = m.data;
          const geom = objData?.geometry;
          const obb = geom?.obb;
          const grasp = objData?.grasp_affordance;
          const centroid = geom?.centroid_xyz || [0, 0, 0];
          const ext = obb?.extent || [1, 1, 1];
          const maxExt = Math.max(...ext, 0.01);
          const scale = 1.2 / maxExt;
          const col = i % 4;
          const row = Math.floor(i / 4);
          const offset = [col * spacing - (Math.min(objs.length, 4) - 1) * spacing / 2, 0, -row * spacing];

          return (
            <group key={m.id} position={offset} scale={[scale, scale, scale]}>
              <group position={[-centroid[0], -centroid[1], -centroid[2]]}>
                <Model url={m.url} poseFlat={null} color={m.color} />
                {showOBB && obb && (
                  <OBBBox center={obb.center} extent={obb.extent} axes={obb.axes} color={m.color} />
                )}
              </group>
              {showGrasp && grasp?.best_grasp && (
                <GraspArrow
                  position={[0, 0, 0]}
                  direction={grasp.best_grasp.direction}
                  color={grasp.graspable ? '#22c55e' : '#ef4444'}
                  length={0.4 / scale}
                />
              )}
              <Html position={[0, -0.8 / scale, 0]} center style={{ pointerEvents: 'none' }}>
                <div className="inv-label" style={{ borderColor: m.color }}>
                  {objData?.label || `obj_${m.id}`}
                </div>
              </Html>
            </group>
          );
        })}
      </Suspense>

      <OrbitControls makeDefault />
      <Grid infiniteGrid fadeDistance={8} sectionColor="#334155" cellColor="#1e293b" />
      <Environment preset="studio" />
    </Canvas>
  );
}

// ── Scene: Object-centric Map (world coordinates + pose graph) ───────────

function MapScene({ models, worldModel, showPoseGraph, showOBB }) {
  const poseGraph = worldModel?._pose_graph;
  const objPositions = useMemo(() => {
    const pos = {};
    models.forEach(m => {
      const geom = m.data?.geometry;
      if (geom?.centroid_xyz) {
        pos[`obj_${m.id}`] = geom.centroid_xyz;
      }
    });
    return pos;
  }, [models]);

  const sceneCenter = useMemo(() => {
    const centroids = models.map(m => m.data?.geometry?.centroid_xyz).filter(Boolean);
    if (centroids.length === 0) return [0, 0, 3];
    const avg = [0, 0, 0];
    centroids.forEach(c => { avg[0] += c[0]; avg[1] += c[1]; avg[2] += c[2]; });
    return avg.map(v => v / centroids.length);
  }, [models]);

  return (
    <Canvas camera={{ position: [sceneCenter[0] + 3, sceneCenter[1] + 3, sceneCenter[2] + 3], fov: 50 }}>
      <ambientLight intensity={0.5} />
      <directionalLight position={[5, 10, 5]} intensity={1.5} castShadow />
      <pointLight position={[-5, 5, -5]} intensity={0.5} />

      <Suspense fallback={null}>
        {models.map((m, i) => (
          <group key={m.id}>
            <Model url={m.url} poseFlat={m.poseFlat} color={m.color} />
            {showOBB && m.data?.geometry?.obb && (
              <OBBBox
                center={m.data.geometry.obb.center}
                extent={m.data.geometry.obb.extent}
                axes={m.data.geometry.obb.axes}
                color={m.color}
              />
            )}
          </group>
        ))}
      </Suspense>

      {showPoseGraph && poseGraph?.edges?.map((edge, i) => {
        const from = objPositions[edge.from];
        const to = objPositions[edge.to];
        if (!from || !to) return null;
        return <PoseEdge key={i} from={from} to={to} type={edge.type} />;
      })}

      {showPoseGraph && poseGraph?.nodes?.filter(n => n.type === 'camera').map((n, i) => (
        <CameraFrustum key={`cam_${i}`} position={n.position} />
      ))}

      <CameraFrustum position={[0, 0, 0]} color="#64748b" scale={0.05} />

      <OrbitControls makeDefault target={sceneCenter} />
      <Grid infiniteGrid fadeDistance={10} sectionColor="#334155" cellColor="#1e293b" />
      <Environment preset="city" />
    </Canvas>
  );
}

// ── Sidebar: Object detail cards ─────────────────────────────────────────

function ObjectCard({ m }) {
  const [expanded, setExpanded] = useState(false);
  const d = m.data;
  if (!d) return null;

  const acc = d.accessibility?.directional_accessibility || {};
  const accValues = Object.values(acc);
  const avgAcc = accValues.length > 0 ? (accValues.reduce((a, b) => a + b, 0) / accValues.length) * 100 : 0;
  const obsRatio = ((d.occlusion?.observed_volume_ratio || 0) * 100).toFixed(1);
  const geom = d.geometry || {};
  const grasp = d.grasp_affordance || {};
  const shape = geom.shape_class || 'unknown';

  return (
    <div className="object-card" onClick={() => setExpanded(!expanded)}>
      <div className="object-header">
        <div>
          <div className="object-title" style={{ color: m.color }}>
            {d.label || `Object ${m.id}`}
          </div>
          <div className="object-shape">{shape}</div>
        </div>
        <div className="object-class">Class {d.class_id}</div>
      </div>

      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label"><Eye size={12} /> VOD</div>
          <div className="metric-value">{obsRatio}%</div>
        </div>
        <div className="metric-box">
          <div className="metric-label"><Layers size={12} /> Occ by</div>
          <div className="metric-value">
            {d.occlusion?.occluded_by?.length > 0
              ? `[${d.occlusion.occluded_by.join(', ')}]`
              : 'None'}
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label"><Box size={12} /> Points</div>
          <div className="metric-value">{(geom.point_count || 0).toLocaleString()}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label"><Target size={12} /> Grasp</div>
          <div className="metric-value" style={{ color: grasp.graspable ? '#22c55e' : '#94a3b8' }}>
            {grasp.graspable ? `✓ ${(grasp.best_grasp?.confidence * 100 || 0).toFixed(0)}%` : '—'}
          </div>
        </div>
      </div>

      <div className="accessibility-bar">
        <div className="acc-label">
          <span>Overall Accessibility (GAI)</span>
          <span>{avgAcc.toFixed(0)}%</span>
        </div>
        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${avgAcc}%` }} />
        </div>
      </div>

      {expanded && (
        <div className="expanded-details">
          {geom.obb && (
            <div className="detail-section">
              <div className="detail-title">Oriented Bounding Box</div>
              <div className="detail-row">
                <span>Extent</span>
                <span>{geom.obb.extent.map(v => v.toFixed(3)).join(' × ')} m</span>
              </div>
              <div className="detail-row">
                <span>OBB Volume</span>
                <span>{(geom.obb.volume * 1e6).toFixed(1)} cm³</span>
              </div>
              {geom.convex_hull_volume_m3 > 0 && (
                <div className="detail-row">
                  <span>Hull Volume</span>
                  <span>{(geom.convex_hull_volume_m3 * 1e6).toFixed(1)} cm³</span>
                </div>
              )}
            </div>
          )}

          {geom.normals && (
            <div className="detail-section">
              <div className="detail-title">Surface Analysis</div>
              <div className="detail-row">
                <span>Planarity</span>
                <span>{(geom.normals.planarity * 100).toFixed(1)}%</span>
              </div>
              <div className="detail-row">
                <span>Sphericity</span>
                <span>{(geom.normals.sphericity * 100).toFixed(1)}%</span>
              </div>
              {geom.curvature && (
                <div className="detail-row">
                  <span>Mean Curvature</span>
                  <span>{geom.curvature.mean_curvature?.toFixed(4)}</span>
                </div>
              )}
            </div>
          )}

          {geom.curvature?.curvature_histogram?.length > 0 && (
            <div className="detail-section">
              <div className="detail-title">Curvature Distribution</div>
              <div className="curvature-hist">
                {geom.curvature.curvature_histogram.map((v, i) => (
                  <div key={i} className="hist-bar" style={{ height: `${v * 50}px` }} />
                ))}
              </div>
            </div>
          )}

          {d.support && (d.support.supported_by?.length > 0 || d.support.supports?.length > 0) && (
            <div className="detail-section">
              <div className="detail-title">Support Relationships</div>
              {d.support.supported_by?.length > 0 && (
                <div className="detail-row">
                  <span><ArrowDown size={12} /> Supported by</span>
                  <span>{d.support.supported_by.map(id => `obj_${id}`).join(', ')}</span>
                </div>
              )}
              {d.support.supports?.length > 0 && (
                <div className="detail-row">
                  <span>Supports</span>
                  <span>{d.support.supports.map(id => `obj_${id}`).join(', ')}</span>
                </div>
              )}
            </div>
          )}

          {grasp.all_grasps && (
            <div className="detail-section">
              <div className="detail-title">Grasp Candidates</div>
              {grasp.all_grasps.map((g, i) => (
                <div key={i} className="detail-row">
                  <span>{g.type}</span>
                  <span style={{ color: g.confidence > 0.5 ? '#22c55e' : g.confidence > 0.2 ? '#f59e0b' : '#ef4444' }}>
                    {(g.confidence * 100).toFixed(0)}% ({(g.grip_width * 100).toFixed(1)}cm)
                  </span>
                </div>
              ))}
            </div>
          )}

          {d.occlusion?.visibility_from_directions && Object.keys(d.occlusion.visibility_from_directions).length > 0 && (
            <div className="detail-section">
              <div className="detail-title">Directional Visibility</div>
              <div className="dir-grid">
                {Object.entries(d.occlusion.visibility_from_directions).map(([dir, val]) => (
                  <div key={dir} className="dir-cell">
                    <span className="dir-name">{dir}</span>
                    <span className="dir-val" style={{ color: val > 0.7 ? '#22c55e' : val > 0.3 ? '#f59e0b' : '#ef4444' }}>
                      {(val * 100).toFixed(0)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ── Main App ─────────────────────────────────────────────────────────────

function App() {
  const [worldModel, setWorldModel] = useState({});
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [activeView, setActiveView] = useState('all');
  const [showOBB, setShowOBB] = useState(true);
  const [showPoseGraph, setShowPoseGraph] = useState(true);
  const [showGrasp, setShowGrasp] = useState(true);

  useEffect(() => {
    let timeoutId;
    async function loadData() {
      try {
        const res = await fetch('/geometric_world_model.json?t=' + Date.now());
        if (!res.ok) throw new Error('Could not load JSON');
        const rawText = await res.text();
        const data = JSON.parse(rawText.replace(/\bNaN\b/g, 'null'));
        setWorldModel(data);

        const loadedModels = [];
        let colorIdx = 0;

        for (const [key, objData] of Object.entries(data)) {
          if (key.startsWith('_')) continue;

          const oid = key.split('_')[1];
          const plyUrl = `/obj_${oid}.ply`;
          const metaUrl = `/obj_${oid}_meta.txt`;

          let poseFlat = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
          try {
            const metaRes = await fetch(metaUrl + '?t=' + Date.now());
            if (metaRes.ok) {
              const metaText = await metaRes.text();
              const lines = metaText.split('\n');
              const parsedPose = [];
              for (let i = 2; i < 6; i++) {
                if (lines[i]) parsedPose.push(...lines[i].trim().split(/\s+/).map(Number));
              }
              if (parsedPose.length === 16) poseFlat = parsedPose;
            }
          } catch (e) { /* meta fetch failed */ }

          loadedModels.push({
            id: oid,
            url: plyUrl,
            poseFlat,
            color: COLORS[colorIdx % COLORS.length],
            data: objData,
          });
          colorIdx++;
        }

        setModels(loadedModels);
        setLoading(false);
      } catch (err) {
        console.error(err);
        setLoading(false);
      }
      timeoutId = setTimeout(loadData, 3000);
    }
    loadData();
    return () => clearTimeout(timeoutId);
  }, []);

  const poseGraph = worldModel?._pose_graph || {};
  const modelsWithGeometry = models.filter(m => {
    const g = m.data?.geometry;
    return g && (g.point_count > 0 || g.centroid_xyz || g.bbox_extent_xyz);
  });
  const sceneSummary = worldModel?._scene_summary || {
    total_objects: models.filter(m => m.data && !m.data._pose_graph).length,
    objects_with_geometry: modelsWithGeometry.length,
    graspable_objects: models.filter(m => m.data?.grasp_affordance?.graspable).length,
    pose_graph_edges: poseGraph.edges?.length || 0,
  };

  return (
    <div className="dashboard">
      {/* ── Top bar ── */}
      <header className="topbar">
        <div className="topbar-left">
          <h1 className="topbar-title">MID-Fusion</h1>
          <span className="topbar-tag">Object-Centric SLAM</span>
        </div>
        <div className="topbar-center">
          <button className={`view-btn ${activeView === 'all' ? 'active' : ''}`} onClick={() => setActiveView('all')}>All Views</button>
          <button className={`view-btn ${activeView === 'live' ? 'active' : ''}`} onClick={() => setActiveView('live')}>Live Frame</button>
          <button className={`view-btn ${activeView === 'inventory' ? 'active' : ''}`} onClick={() => setActiveView('inventory')}>Object Inventory</button>
          <button className={`view-btn ${activeView === 'map' ? 'active' : ''}`} onClick={() => setActiveView('map')}>Object Map</button>
        </div>
        <div className="topbar-right">
          <label className="toggle-label">
            <input type="checkbox" checked={showOBB} onChange={() => setShowOBB(!showOBB)} />
            OBB
          </label>
          <label className="toggle-label">
            <input type="checkbox" checked={showPoseGraph} onChange={() => setShowPoseGraph(!showPoseGraph)} />
            Pose Graph
          </label>
          <label className="toggle-label">
            <input type="checkbox" checked={showGrasp} onChange={() => setShowGrasp(!showGrasp)} />
            Grasps
          </label>
        </div>
      </header>

      {/* ── Main content ── */}
      <div className="main-content">
        <div className={`panels ${activeView}`}>
          {/* Live Frame View */}
          {(activeView === 'all' || activeView === 'live') && (
            <div className="panel">
              <div className="panel-header">
                <span className="panel-icon live-dot" />
                Live Frame View
              </div>
              <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', background: '#000' }}>
                <img
                  src="/live_frame.png"
                  alt="RGB Frame"
                  style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
                  onError={(e) => { e.target.style.display = 'none'; }}
                />
              </div>
            </div>
          )}

          {/* Reconstructed Object Inventory */}
          {(activeView === 'all' || activeView === 'inventory') && (
            <div className="panel">
              <div className="panel-header">
                <Box size={14} /> Reconstructed Object Inventory
                <span className="panel-count">{modelsWithGeometry.length} objects</span>
              </div>
              <div className="panel-canvas">
                {modelsWithGeometry.length > 0 ? (
                  <InventoryScene
                    models={modelsWithGeometry}
                    worldModel={worldModel}
                    showOBB={showOBB}
                    showGrasp={showGrasp}
                  />
                ) : (
                  <div className="empty-panel">Waiting for reconstructed objects...</div>
                )}
              </div>
            </div>
          )}

          {/* Object-centric Map */}
          {(activeView === 'all' || activeView === 'map') && (
            <div className="panel">
              <div className="panel-header">
                <BarChart3 size={14} /> Object-centric Map
                {poseGraph.edges && (
                  <span className="panel-count">
                    {poseGraph.edges.length} edges
                  </span>
                )}
              </div>
              <div className="panel-canvas">
                {modelsWithGeometry.length > 0 ? (
                  <MapScene
                    models={modelsWithGeometry}
                    worldModel={worldModel}
                    showPoseGraph={showPoseGraph}
                    showOBB={showOBB}
                  />
                ) : (
                  <div className="empty-panel">Waiting for map data...</div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* ── Sidebar ── */}
        <div className="sidebar">
          <div className="sidebar-header">
            <h2>Geometric World Model</h2>
            <p>Fusion++ style per-object analysis with robotic grasp inference</p>
          </div>

          {/* Scene summary */}
          <div className="scene-summary">
            <div className="summary-item">
              <span>Objects</span>
              <span className="summary-val">{sceneSummary.total_objects || 0}</span>
            </div>
            <div className="summary-item">
              <span>With Geometry</span>
              <span className="summary-val">{sceneSummary.objects_with_geometry || 0}</span>
            </div>
            <div className="summary-item">
              <span>Graspable</span>
              <span className="summary-val" style={{ color: '#22c55e' }}>
                {sceneSummary.graspable_objects || 0}
              </span>
            </div>
            <div className="summary-item">
              <span>Pose Graph Edges</span>
              <span className="summary-val">{sceneSummary.pose_graph_edges || 0}</span>
            </div>
          </div>

          {/* Pose graph legend */}
          {poseGraph.edges?.length > 0 && (
            <div className="graph-legend">
              <div className="legend-title">Pose Graph</div>
              <div className="legend-item"><span className="legend-dot" style={{ background: '#ef4444' }} /> Contact</div>
              <div className="legend-item"><span className="legend-dot" style={{ background: '#f59e0b' }} /> Proximity</div>
              <div className="legend-item"><span className="legend-dot" style={{ background: '#64748b' }} /> Spatial</div>
              <div className="legend-item"><span className="legend-dot" style={{ background: '#22c55e' }} /> Camera</div>
            </div>
          )}

          {/* Object cards */}
          <div className="object-list">
            {models.filter(m => m.data).map(m => (
              <ObjectCard key={m.id} m={m} />
            ))}
            {models.length === 0 && !loading && (
              <div className="empty-panel">No objects loaded yet.</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
