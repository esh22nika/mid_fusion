import React, { useState, useEffect, Suspense } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Environment, Grid } from '@react-three/drei';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader';
import { useLoader } from '@react-three/fiber';
import * as THREE from 'three';
import { Activity, Box, Eye, Layers } from 'lucide-react';
import './index.css';

const COLORS = [
  '#3b82f6', // blue
  '#10b981', // green
  '#f43f5e', // red
  '#f59e0b', // yellow
  '#8b5cf6', // purple
];

function Model({ url, poseFlat, color }) {
  const geometry = useLoader(PLYLoader, url);
  const meshRef = React.useRef();

  useEffect(() => {
    if (geometry) {
      geometry.computeVertexNormals();
    }
    if (meshRef.current && poseFlat) {
      const mat = new THREE.Matrix4().set(...poseFlat);
      meshRef.current.matrixAutoUpdate = false;
      meshRef.current.matrix.copy(mat);
    }
  }, [poseFlat, geometry]);

  return (
    <mesh ref={meshRef} geometry={geometry}>
      <meshStandardMaterial color={color} side={THREE.DoubleSide} roughness={0.5} metalness={0.2} />
    </mesh>
  );
}

function Scene({ models }) {
  return (
    <Canvas camera={{ position: [2, 2, 2], fov: 50 }}>
      <ambientLight intensity={0.5} />
      <directionalLight position={[5, 10, 5]} intensity={1.5} castShadow />
      <pointLight position={[-5, 5, -5]} intensity={0.5} />
      
      <Suspense fallback={null}>
        {models.map((m, i) => (
          <Model key={m.id} url={m.url} poseFlat={m.poseFlat} color={m.color} />
        ))}
      </Suspense>

      <OrbitControls makeDefault />
      <Grid infiniteGrid fadeDistance={10} sectionColor="#334155" cellColor="#1e293b" />
      <Environment preset="city" />
    </Canvas>
  );
}

function App() {
  const [worldModel, setWorldModel] = useState({});
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function loadData() {
      try {
        const res = await fetch('/geometric_world_model.json');
        if (!res.ok) throw new Error("Could not load JSON");
        const rawText = await res.text();
        const data = JSON.parse(rawText.replace(/\bNaN\b/g, "null"));
        setWorldModel(data);

        const loadedModels = [];
        let colorIdx = 0;

        for (const [key, objData] of Object.entries(data)) {
          if (!objData.geometry || !objData.geometry.centroid_xyz) continue;
          
          const oid = key.split('_')[1];
          const plyUrl = `/obj_${oid}.ply`;
          const metaUrl = `/obj_${oid}_meta.txt`;
          
          let poseFlat = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]; // identity fallback

          try {
            const metaRes = await fetch(metaUrl);
            if (metaRes.ok) {
              const metaText = await metaRes.text();
              const lines = metaText.split('\n');
              const parsedPose = [];
              for (let i = 2; i < 6; i++) {
                if (lines[i]) {
                  parsedPose.push(...lines[i].trim().split(/\s+/).map(Number));
                }
              }
              if (parsedPose.length === 16) poseFlat = parsedPose;
            }
          } catch (e) {
            console.error("Meta fetch failed", e);
          }

          loadedModels.push({
            id: oid,
            url: plyUrl,
            poseFlat,
            color: COLORS[colorIdx % COLORS.length],
            data: objData
          });
          colorIdx++;
        }

        // Manually load background obj_0
        try {
          const bgPlyUrl = `/obj_0.ply`;
          const bgMetaUrl = `/obj_0_meta.txt`;
          let poseFlat = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
          const metaRes = await fetch(bgMetaUrl);
          if (metaRes.ok) {
            const metaText = await metaRes.text();
            const lines = metaText.split('\n');
            const parsedPose = [];
            for (let i = 2; i < 6; i++) {
              if (lines[i]) {
                parsedPose.push(...lines[i].trim().split(/\s+/).map(Number));
              }
            }
            if (parsedPose.length === 16) poseFlat = parsedPose;
            
            loadedModels.unshift({
              id: '0',
              url: bgPlyUrl,
              poseFlat,
              color: '#94a3b8', // Gray stuff
              data: null
            });
          }
        } catch (e) {
          console.error("Could not load background obj_0", e);
        }
        
        setModels(loadedModels);
        setLoading(false);
      } catch (err) {
        console.error(err);
        setLoading(false);
      }
    }
    loadData();
  }, []);

  return (
    <div className="dashboard">
      <div className="canvas-container" style={{ display: 'flex', flexDirection: 'column' }}>
        <div className="overlay-info" style={{ zIndex: 10 }}>
          <div className="overlay-title">MID-Fusion Live Demo</div>
          <div className="overlay-subtitle">Live Stream from C++ Pipeline via X11</div>
        </div>
        <iframe 
          src="http://127.0.0.1:6080/vnc.html?host=127.0.0.1&port=6080&path=websockify&autoconnect=true&resize=scale" 
          style={{ width: '100%', height: '100%', border: 'none' }}
          title="MID-Fusion Qt GUI"
        />
      </div>
      
      <div className="sidebar">
        <div className="sidebar-header">
          <h1>Object Map & Inference</h1>
          <p>Semantic properties and occlusion metrics extracted from SLAM.</p>
        </div>
        
        <div className="object-list">
          {models.filter(m => m.data).map(m => {
            const acc = m.data.accessibility.directional_accessibility;
            const avgAcc = ((acc.top + acc.front + acc.back + acc.left + acc.right) / 5) * 100;
            const obsRatio = (m.data.occlusion.observed_volume_ratio * 100).toFixed(1);

            return (
              <div key={m.id} className="object-card">
                <div className="object-header">
                  <div className="object-title" style={{ color: m.color }}>Object {m.id}</div>
                  <div className="object-class">Class {m.data.class_id}</div>
                </div>
                
                <div className="metrics-grid">
                  <div className="metric-box">
                    <div className="metric-label"><Eye size={12} style={{display:'inline', marginRight: '4px'}}/> VOD</div>
                    <div className="metric-value">{obsRatio}%</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label"><Layers size={12} style={{display:'inline', marginRight: '4px'}}/> Occ by</div>
                    <div className="metric-value">{m.data.occlusion.occluded_by.length > 0 ? `[${m.data.occlusion.occluded_by.join(', ')}]` : 'None'}</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label"><Box size={12} style={{display:'inline', marginRight: '4px'}}/> Points</div>
                    <div className="metric-value">{m.data.geometry.point_count.toLocaleString()}</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label"><Activity size={12} style={{display:'inline', marginRight: '4px'}}/> State</div>
                    <div className="metric-value" style={{ textTransform: 'capitalize' }}>{m.data.occlusion.occlusion_type}</div>
                  </div>
                </div>

                <div className="accessibility-bar">
                  <div className="acc-label">
                    <span>Overall Accessibility (GAI)</span>
                    <span>{avgAcc.toFixed(0)}%</span>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${avgAcc}%` }}></div>
                  </div>
                </div>
              </div>
            );
          })}
          
          {models.length === 0 && !loading && (
            <div style={{ padding: '1rem', color: '#94a3b8' }}>No objects loaded.</div>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
