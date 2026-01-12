"""
3D shape morphing visualization for the object plane before quotient operations.

This module provides interactive 3D visualizations showing smooth morphing between
geometric shapes (sphere → cube → dodecahedron), representing transformations in
the original vector space before symmetry quotient is applied.
"""

from IPython.display import HTML, display


def create_shape_morph_html(
    title="Shape Morphing in Object Plane",
    subtitle="Before Quotient Operation",
    enable_controls=True,
    auto_rotate=True,
    initial_shape=0,
):
    """
    Generate HTML/JavaScript code for 3D shape morphing visualization.

    This visualization demonstrates smooth interpolation between different geometric
    shapes in 3D space, which can represent transformations in the original vector
    space before applying symmetry operations.

    Parameters
    ----------
    title : str, optional
        Main title displayed at the top of the visualization.
        Default: "Shape Morphing in Object Plane"
    subtitle : str, optional
        Subtitle displayed below the title.
        Default: "Before Quotient Operation"
    enable_controls : bool, optional
        Whether to show interactive controls (buttons and slider).
        Default: True
    auto_rotate : bool, optional
        Whether to enable automatic rotation of the shape.
        Default: True
    initial_shape : int, optional
        Initial shape to display (0=sphere, 1=cube, 2=dodecahedron).
        Default: 0 (sphere)

    Returns
    -------
    str
        HTML code containing the complete 3D visualization.

    Examples
    --------
    >>> from quotient_probes.visualization import display_shape_morph
    >>> display_shape_morph()  # Display with default settings

    >>> # Customize the visualization
    >>> display_shape_morph(
    ...     title="Vector Space Transformation",
    ...     auto_rotate=False,
    ...     initial_shape=1  # Start with cube
    ... )
    """
    controls_style = "" if enable_controls else "display: none;"
    auto_rotate_js = "true" if auto_rotate else "false"

    html_code = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <style>
            body {{ margin: 0; overflow: hidden; background-color: #111; font-family: 'Segoe UI', sans-serif; }}
            #ui {{
                position: absolute; top: 20px; width: 100%; text-align: center;
                color: white; pointer-events: none; text-shadow: 0 2px 10px rgba(0,0,0,0.5);
            }}
            .title {{ font-size: 24px; font-weight: 900; letter-spacing: 2px; color: #ff0055; }}
            .subtitle {{ font-size: 14px; color: #ccc; margin-top: 5px; }}

            #controls {{
                position: absolute; bottom: 30px; left: 50%; transform: translateX(-50%);
                background: rgba(255,255,255,0.1); padding: 15px 30px; border-radius: 50px;
                backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,0.2);
                display: flex; gap: 20px; align-items: center; pointer-events: auto;
                {controls_style}
            }}
            button {{
                background: rgba(255,255,255,0.2); border: none; color: white; padding: 10px 20px;
                border-radius: 20px; font-weight: bold; cursor: pointer; transition: 0.2s;
            }}
            button:hover {{ background: #ff0055; }}
            button.active {{ background: #ff0055; box-shadow: 0 0 15px #ff0055; }}

            #slider-container {{ display: flex; flex-direction: column; align-items: center; }}
            input[type=range] {{ width: 200px; accent-color: #ff0055; }}
        </style>

        <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    </head>
    <body>

        <div id="ui">
            <div class="title">{title}</div>
            <div class="subtitle">{subtitle}</div>
        </div>

        <div id="controls">
            <button id="btn-sphere" onclick="setTarget(0)">Sphere</button>
            <button id="btn-cube" onclick="setTarget(1)">Cube</button>
            <button id="btn-dodeca" onclick="setTarget(2)">Dodeca</button>
            <div id="slider-container">
                <span style="font-size:10px; color:#aaa; margin-bottom:5px;">MORPH FACTOR</span>
                <input type="range" id="morph-slider" min="0" max="2" step="0.01" value="{initial_shape}">
            </div>
        </div>

        <script>
            // --- 1. TEXTURE GENERATOR ---
            function createMagicTexture() {{
                const canvas = document.createElement('canvas');
                const size = 1024;
                canvas.width = size; canvas.height = size / 2;
                const ctx = canvas.getContext('2d');

                // Background
                ctx.fillStyle = '#000000'; ctx.fillRect(0,0,size,size/2);

                const colors = ['#ff0055', '#00d2ff', '#44ff00', '#ffaa00'];
                const labels = ['TOPOLOGY', 'ENTROPY', 'GEOMETRY', 'MANIFOLD'];
                const symbols = ['α', 'β', 'γ', 'δ'];

                const w = size / 4;
                const h = size / 2;

                // Draw Panels
                for(let i=0; i<4; i++) {{
                    ctx.fillStyle = colors[i];
                    ctx.fillRect(i*w + 10, 50, w - 20, h - 100);

                    ctx.fillStyle = 'white';
                    ctx.font = 'bold 30px Arial';
                    ctx.textAlign = 'center';
                    ctx.fillText(labels[i], i*w + w/2, h/2 - 20);

                    ctx.font = 'bold 80px Courier New';
                    ctx.fillText(symbols[i], i*w + w/2, h/2 + 60);

                    ctx.strokeStyle = 'white';
                    ctx.lineWidth = 5;
                    ctx.strokeRect(i*w + 10, 50, w - 20, h - 100);
                }}

                // Polar caps
                ctx.fillStyle = '#ffffff';
                ctx.fillRect(0, 0, size, 40);
                ctx.fillRect(0, h-40, size, 40);

                const tex = new THREE.CanvasTexture(canvas);
                return tex;
            }}

            // --- 2. SETUP ---
            const scene = new THREE.Scene();
            scene.background = new THREE.Color(0x111111);
            scene.fog = new THREE.FogExp2(0x111111, 0.04);

            const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
            camera.position.set(0, 0, 5);

            const renderer = new THREE.WebGLRenderer({{ antialias: true }});
            renderer.setSize(window.innerWidth, window.innerHeight);
            renderer.setPixelRatio(window.devicePixelRatio);
            document.body.appendChild(renderer.domElement);

            const controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;
            controls.autoRotate = {auto_rotate_js};
            controls.autoRotateSpeed = 2.0;

            // --- 3. LIGHTING ---
            const ambient = new THREE.AmbientLight(0xffffff, 0.5);
            scene.add(ambient);

            const light = new THREE.PointLight(0xffffff, 1, 20);
            light.position.set(5, 5, 5);
            scene.add(light);

            const rim = new THREE.DirectionalLight(0xff0055, 1.5);
            rim.position.set(-5, 0, -2);
            scene.add(rim);

            // --- 4. MATH ENGINE: UNIVERSAL RADIUS ---

            function getSphereR() {{ return 1.3; }}

            function getCubeR(x, y, z) {{
                const maxVal = Math.max(Math.abs(x), Math.max(Math.abs(y), Math.abs(z)));
                const d = 1.0;
                return (d / maxVal) * 1.3;
            }}

            function getDodecaR(x, y, z) {{
                const phi = 1.6180339887;
                const ax = Math.abs(x);
                const ay = Math.abs(y);
                const az = Math.abs(z);

                const norm = Math.sqrt(1 + phi*phi);

                let maxDot = 0;
                maxDot = Math.max(maxDot, (ay + az*phi)/norm);
                maxDot = Math.max(maxDot, (ax + ay*phi)/norm);
                maxDot = Math.max(maxDot, (ax*phi + az)/norm);

                const d_inscribed = 1.0;
                return (d_inscribed / maxDot) * 1.3;
            }}

            // --- 5. THE MESH ---
            const geometry = new THREE.SphereGeometry(1, 128, 128);
            const origPos = geometry.attributes.position.array.slice();

            const tex = createMagicTexture();

            const material = new THREE.MeshPhysicalMaterial({{
                map: tex,
                color: 0xffffff,
                roughness: 0.2,
                metalness: 0.1,
                clearcoat: 0.5,
                side: THREE.DoubleSide
            }});
            const mesh = new THREE.Mesh(geometry, material);
            scene.add(mesh);

            // Wireframe Overlay
            const wireGeo = new THREE.WireframeGeometry(geometry);
            const wireMat = new THREE.LineBasicMaterial({{ color: 0xff0055, transparent: true, opacity: 0.1 }});
            const wire = new THREE.LineSegments(wireGeo, wireMat);
            mesh.add(wire);

            // --- 6. ANIMATION ---
            let targetMorph = {initial_shape};
            let currentMorph = {initial_shape};

            window.setTarget = function(val) {{
                targetMorph = val;
                document.getElementById('btn-sphere').className = val==0?'active':'';
                document.getElementById('btn-cube').className = val==1?'active':'';
                document.getElementById('btn-dodeca').className = val==2?'active':'';
            }}

            const slider = document.getElementById('morph-slider');
            slider.addEventListener('input', (e) => {{
                targetMorph = parseFloat(e.target.value);
                if(Math.abs(targetMorph)<0.1) setTarget(0);
                if(Math.abs(targetMorph-1)<0.1) setTarget(1);
                if(Math.abs(targetMorph-2)<0.1) setTarget(2);
            }});

            function animate() {{
                requestAnimationFrame(animate);

                currentMorph += (targetMorph - currentMorph) * 0.05;
                slider.value = currentMorph;

                const pos = mesh.geometry.attributes.position.array;

                for(let i=0; i<pos.length; i+=3) {{
                    const x = origPos[i]; const y = origPos[i+1]; const z = origPos[i+2];

                    const rSphere = 1.3;
                    const rCube = getCubeR(x,y,z);
                    const rDodeca = getDodecaR(x,y,z);

                    let rFinal = rSphere;

                    if (currentMorph <= 1) {{
                        const t = currentMorph;
                        rFinal = rSphere * (1-t) + rCube * t;
                    }} else {{
                        const t = currentMorph - 1;
                        rFinal = rCube * (1-t) + rDodeca * t;
                    }}

                    pos[i] = x * rFinal;
                    pos[i+1] = y * rFinal;
                    pos[i+2] = z * rFinal;
                }}

                mesh.geometry.attributes.position.needsUpdate = true;
                mesh.geometry.computeVertexNormals();

                controls.update();
                renderer.render(scene, camera);
            }}
            animate();

            setTarget({initial_shape});

            window.addEventListener('resize', () => {{
                camera.aspect = window.innerWidth / window.innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(window.innerWidth, window.innerHeight);
            }});
        </script>
    </body>
    </html>
    """
    return html_code


def display_shape_morph(
    title="Shape Morphing in Object Plane",
    subtitle="Before Quotient Operation",
    enable_controls=True,
    auto_rotate=True,
    initial_shape=0,
):
    """
    Display interactive 3D shape morphing visualization in Jupyter notebook.

    This function creates and displays a 3D visualization showing smooth morphing
    between geometric shapes (sphere → cube → dodecahedron). The shapes represent
    different states in the original vector space before symmetry quotient operations
    are applied.

    The visualization uses Three.js for 3D rendering and provides:
    - Interactive camera controls (orbit, zoom, pan)
    - Shape transition buttons (Sphere, Cube, Dodecahedron)
    - Continuous morph factor slider
    - Textured surfaces showing topological labels

    Parameters
    ----------
    title : str, optional
        Main title displayed at the top of the visualization.
        Default: "Shape Morphing in Object Plane"
    subtitle : str, optional
        Subtitle displayed below the title.
        Default: "Before Quotient Operation"
    enable_controls : bool, optional
        Whether to show interactive controls (buttons and slider).
        Set to False for presentation mode.
        Default: True
    auto_rotate : bool, optional
        Whether to enable automatic rotation of the shape.
        Default: True
    initial_shape : int, optional
        Initial shape to display:
        - 0: Sphere (fully symmetric)
        - 1: Cube (moderate symmetry)
        - 2: Dodecahedron (complex symmetry)
        Default: 0 (sphere)

    Returns
    -------
    None
        Displays the visualization inline in Jupyter notebook.

    Notes
    -----
    - Requires IPython environment (Jupyter notebook/lab)
    - Uses CDN-hosted Three.js library (requires internet connection)
    - Shape morphing is achieved by interpolating radial functions
    - All shapes are parameterized on a unit sphere with varying radii

    Mathematical Background
    -----------------------
    Each shape is represented as a radial function r(θ, φ) in spherical coordinates:

    - **Sphere**: r = constant (highest symmetry)
    - **Cube**: r = d / max(|x|, |y|, |z|) (octahedral symmetry)
    - **Dodecahedron**: r = d / max(n_i · v) for face normals n_i (icosahedral symmetry)

    The morphing interpolates these radial functions smoothly, creating a continuous
    transformation between different symmetry groups.

    Examples
    --------
    Basic usage:

    >>> from quotient_probes.visualization import display_shape_morph
    >>> display_shape_morph()

    Customize appearance:

    >>> display_shape_morph(
    ...     title="Vector Space Transformation",
    ...     subtitle="Pre-Quotient Geometry",
    ...     auto_rotate=False,
    ...     initial_shape=1
    ... )

    Presentation mode (no controls):

    >>> display_shape_morph(
    ...     title="Symmetry Groups",
    ...     enable_controls=False,
    ...     auto_rotate=True,
    ...     initial_shape=2
    ... )

    See Also
    --------
    plot_decomposition : Visualize symmetry decomposition
    plot_eigenspace_energy : Show energy distribution in eigenspaces
    """
    html_code = create_shape_morph_html(
        title=title,
        subtitle=subtitle,
        enable_controls=enable_controls,
        auto_rotate=auto_rotate,
        initial_shape=initial_shape,
    )
    display(HTML(html_code))


def display_coherence_morph(coherence_values, involution_name="reverse"):
    """
    Display shape morphing synchronized with coherence parameter α.

    This function creates a visualization where the morph factor is driven by
    coherence values from symmetry decomposition:

    - α ≈ 0 (antisymmetric) → Sphere (simple geometry)
    - α ≈ 0.5 (balanced) → Cube (moderate complexity)
    - α ≈ 1 (symmetric) → Dodecahedron (high complexity)

    Parameters
    ----------
    coherence_values : array-like
        Coherence values α ∈ [0, 1] from symmetry analysis.
        Can be a single value or array of values (uses mean).
    involution_name : str, optional
        Name of the involution used (for display).
        Default: "reverse"

    Returns
    -------
    None
        Displays the visualization inline in Jupyter notebook.

    Examples
    --------
    >>> import numpy as np
    >>> from quotient_probes import SymmetryProbe
    >>> from quotient_probes.visualization import display_coherence_morph
    >>>
    >>> # Analyze a signal
    >>> signal = np.sin(np.linspace(0, 4*np.pi, 64))
    >>> probe = SymmetryProbe(signal, involution='reverse')
    >>> alpha, _, _ = probe.analyze()
    >>>
    >>> # Display morphing based on coherence
    >>> display_coherence_morph(alpha, involution_name='reverse')
    """
    import numpy as np

    # Convert to numpy array and compute mean if needed
    alpha_array = np.atleast_1d(coherence_values)
    alpha_mean = np.mean(alpha_array)

    # Map coherence [0, 1] to morph factor [0, 2]
    # α=0 (antisymmetric) → morph=0 (sphere)
    # α=0.5 (balanced) → morph=1 (cube)
    # α=1 (symmetric) → morph=2 (dodecahedron)
    morph_factor = alpha_mean * 2.0

    # Determine initial shape
    if alpha_mean < 0.33:
        initial_shape = 0
        shape_name = "Sphere (Low Symmetry)"
    elif alpha_mean < 0.67:
        initial_shape = 1
        shape_name = "Cube (Balanced)"
    else:
        initial_shape = 2
        shape_name = "Dodecahedron (High Symmetry)"

    title = f"Coherence-Driven Morph (α = {alpha_mean:.3f})"
    subtitle = f"{involution_name} involution → {shape_name}"

    html_code = create_shape_morph_html(
        title=title,
        subtitle=subtitle,
        enable_controls=True,
        auto_rotate=True,
        initial_shape=initial_shape,
    )

    # Modify to set slider to exact coherence value
    html_code = html_code.replace(
        f'let targetMorph = {initial_shape};',
        f'let targetMorph = {morph_factor:.3f};',
    )
    html_code = html_code.replace(
        f'let currentMorph = {initial_shape};',
        f'let currentMorph = {morph_factor:.3f};',
    )

    display(HTML(html_code))
