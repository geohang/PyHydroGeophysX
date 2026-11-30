"""
3D Mesh utilities for geophysical modeling and inversion.

This module provides tools for creating 3D meshes using GMSH and PyGIMLi
for applications such as 3D ERT forward modeling and inversion.
"""

import os
import subprocess
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pygimli as pg
import pygimli.meshtools as mt

try:
    from pygimli.meshtools import readGmsh
    GMSH_AVAILABLE = True
except ImportError:
    GMSH_AVAILABLE = False

try:
    import pyvista as pv
    PYVISTA_AVAILABLE = True
except ImportError:
    PYVISTA_AVAILABLE = False


#: Marker a zone outline carries in a plan triangulation so Triangle keeps it;
#: cleared once the triangulation is built, since PyGIMLi drops the smoothness
#: across marked edges and faces, which is a choice of its own.
_ZONE_EDGE = 11


def _add_zone_outlines(plc: pg.Mesh, zones: Optional[List[Dict]]) -> None:
    """Add every zone's outline in plan to the 2-D ``plc``, clipped to it.

    A side lying on the rectangle's own boundary is left to the boundary.
    """
    if not zones:
        return
    xy = np.asarray(plc.positions(), dtype=float)[:, :2]
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    tol = 1.0e-6 * max(x1 - x0, y1 - y0, 1.0)
    for zone in zones:
        zx0, zx1 = max(zone["x"][0], x0), min(zone["x"][1], x1)
        zy0, zy1 = max(zone["y"][0], y0), min(zone["y"][1], y1)
        if zx1 - zx0 <= tol or zy1 - zy0 <= tol:
            continue
        corners = [(zx0, zy0), (zx1, zy0), (zx1, zy1), (zx0, zy1)]
        nodes = [plc.createNodeWithCheck(pg.Pos(x, y), tol) for x, y in corners]
        for (ax, ay), (bx, by), a, b in zip(corners, corners[1:] + corners[:1],
                                             nodes, nodes[1:] + nodes[:1]):
            on_side = ((abs(ax - bx) <= tol and min(abs(ax - x0), abs(ax - x1)) <= tol)
                       or (abs(ay - by) <= tol and min(abs(ay - y0), abs(ay - y1)) <= tol))
            if not on_side:
                plc.createEdge(a, b, _ZONE_EDGE)


def _zone_face_depths(zones: List[Dict], topography, z_max: float) -> List[List[float]]:
    """Each zone's ``z`` range as depths below the ground at the zone's centre,
    where the prism mesh gives its top and bottom a layer."""
    depths = []
    for zone in zones:
        cx, cy = float(np.mean(zone["x"])), float(np.mean(zone["y"]))
        try:
            ground = float(topography(cx, cy))
        except Exception:  # noqa: BLE001 - as the node shift does
            ground = float("nan")
        if not np.isfinite(ground):
            ground = float(z_max)
        depths.append([float(value) - ground for value in zone["z"]])
    return depths


def _with_zone_layers(z_vec: np.ndarray, zones: Optional[List[Dict]], topography,
                      z_max: float, spacing: float) -> np.ndarray:
    """The prism layers (depths below the ground, 0 first, downward) with a
    layer at every zone's top and bottom, taken at the zone's centre.

    A regular layer closer to one than a third of ``spacing`` gives way to it,
    so a zone face does not leave a sliver layer beside it. Where the ground
    slopes, :func:`_zone_conforming_depths` then bends these layers to the
    zone's elevation across its outline.
    """
    if not zones:
        return z_vec
    faces = [depth for pair in _zone_face_depths(zones, topography, z_max) for depth in pair]
    z = np.asarray(z_vec, dtype=float)
    faces = np.asarray([f for f in faces if z.min() < f < 0.0], dtype=float)
    if not faces.size:
        return z_vec
    keep = np.min(np.abs(z[:, None] - faces[None, :]), axis=1) > float(spacing) / 3.0
    keep[[0, -1]] = True
    return np.unique(np.round(np.concatenate([z[keep], faces]), 8))[::-1]


def _bend_layers(z_rel: np.ndarray, held: Dict[int, float], gap: float) -> Optional[np.ndarray]:
    """The layer depths ``z_rel`` (0 first, downward) with layer ``k`` moved to
    depth ``held[k]``; the layers between two held ones keep their spacing in
    proportion. The ground stays, and so does the first layer ``gap`` or more
    below the deepest held one that the bend can end on without squeezing or
    stretching the layers above it more than twofold.

    None when that would fold a layer, squeeze or stretch one by more than a
    factor of three, or leave no layer below to end the bend on.
    """
    held = {0: 0.0, **held}
    deepest = max(held)
    below = next((j for j in range(deepest + 1, len(z_rel))
                  if z_rel[j] < held[deepest] - gap
                  and 0.5 <= (held[deepest] - z_rel[j]) / (z_rel[deepest] - z_rel[j]) <= 2.0),
                 None)
    if below is None:
        return None
    held[below] = float(z_rel[below])
    layers = np.asarray(sorted(held))
    depths = np.asarray([held[k] for k in layers], dtype=float)
    ratio = np.diff(depths) / np.diff(z_rel[layers])
    if not np.all((ratio >= 1.0 / 3.0) & (ratio <= 3.0)):
        return None
    bent = np.array(z_rel, dtype=float)
    upto = int(layers[-1]) + 1
    bent[:upto] = -np.interp(-z_rel[:upto], -z_rel[layers], -depths)
    return bent


def _zone_conforming_depths(columns: np.ndarray, ground: np.ndarray, z_rel: np.ndarray,
                            zones: List[Dict], topography, z_max: float,
                            bounds: Tuple[float, float, float, float],
                            spacing: float) -> Tuple[Dict[int, np.ndarray], List[int]]:
    """The layer depths of the plan ``columns`` inside a zone's outline, bent so
    that the zone's top and bottom lie at their elevation all across it.

    Prism layers follow the ground, so the layers :func:`_with_zone_layers` put
    at a zone's top and bottom meet them at the zone's centre only, and where
    the ground slopes they would cut through the zone elsewhere - while the
    zone takes the cells whose centre lies inside the box. Bending the layers
    over its outline, which is in the plan triangulation, makes its faces cell
    faces everywhere. Where a face comes within a third of ``spacing`` of the
    ground or of the mesh's bottom, or passes it, the zone reaches that far.

    ``ground`` is the ground's elevation over each column, ``bounds`` the plan
    rectangle the outlines were clipped to. Returns ``({column: depths}, missed)``,
    ``missed`` the indices of the zones whose faces the layers cannot reach
    without folding a layer or squeezing one to a third (only ever on sloping
    ground); those zones keep the layers as they are and take the cells by
    their centres.
    """
    x0, x1, y0, y1 = bounds
    tol = 1.0e-6 * max(x1 - x0, y1 - y0, 1.0)
    gap = float(spacing) / 3.0
    inner = np.arange(1, len(z_rel) - 1)       # the ground and the bottom stay
    held: Dict[int, Dict[int, float]] = {}
    missed: List[int] = []
    for index, (zone, depths) in enumerate(zip(zones, _zone_face_depths(zones, topography,
                                                                        z_max))):
        faces = []
        for elevation, depth in zip(zone["z"], depths):
            match = inner[np.abs(z_rel[inner] - depth) <= 1.0e-6]
            if match.size:
                faces.append((int(match[0]), float(elevation)))
        zx0, zx1 = max(zone["x"][0], x0), min(zone["x"][1], x1)
        zy0, zy1 = max(zone["y"][0], y0), min(zone["y"][1], y1)
        if not faces or zx1 - zx0 <= tol or zy1 - zy0 <= tol:
            continue
        inside = np.flatnonzero((columns[:, 0] >= zx0 - tol) & (columns[:, 0] <= zx1 + tol)
                                & (columns[:, 1] >= zy0 - tol) & (columns[:, 1] <= zy1 + tol))
        trial: Dict[int, Dict[int, float]] = {}
        for column in inside:
            anchors = dict(held.get(int(column), {}))
            for layer, elevation in faces:
                depth = elevation - float(ground[column])
                if depth > -gap or depth < z_rel[-1] + gap:
                    continue                    # the zone reaches the ground (or the bottom) here
                if abs(anchors.setdefault(layer, depth) - depth) > 1.0e-9:
                    anchors = None              # another zone holds the layer elsewhere
                    break
            if anchors is None or _bend_layers(z_rel, anchors, gap) is None:
                missed.append(index)
                break
            trial[int(column)] = anchors
        else:
            held.update(trial)
    return ({column: _bend_layers(z_rel, anchors, gap)
             for column, anchors in held.items() if anchors}, missed)


# ---------------------------------------------------------------------------
# Mesh3 DCreator
# ---------------------------------------------------------------------------
class Mesh3DCreator:
    """
    Class for creating 3D meshes for geophysical modeling.
    
    This class provides methods for creating complex 3D meshes with electrode
    positions embedded, suitable for ERT, SRT, and other geophysical applications.
    
    Example
    -------
    >>> creator = Mesh3DCreator(create_directory=False)
    >>> electrode_positions = creator.create_surface_electrode_array(
    ...     nx=5, ny=3, dx=2.0, dy=2.0)
    >>> len(electrode_positions)
    15
    >>> # Meshing runs gmsh, which must be installed and on PATH.
    >>> mesh = creator.create_box_mesh(  # doctest: +SKIP
    ...     length=10.0, width=5.0, height=3.0,
    ...     electrode_positions=electrode_positions, output_name='my_mesh')
    """
    
    def __init__(self, 
                 gmsh_path: str = 'gmsh',
                 mesh_directory: str = './mesh_output',
                 elec_refinement: float = 0.05,
                 node_refinement: float = 0.1,
                 attractor_distance: float = 0.3,
                 create_directory: bool = True):
        """
        Initialize 3D mesh creator.

        Parameters
        ----------
        gmsh_path : str
            Path to gmsh executable (default: 'gmsh' assumes it's in PATH)
        mesh_directory : str
            Directory for mesh output files
        elec_refinement : float
            Mesh refinement size at electrode positions (in meters)
        node_refinement : float
            Mesh refinement size at corner nodes (in meters)
        attractor_distance : float
            Maximum distance for attractor field effect (in meters)
        create_directory : bool
            Create ``mesh_directory`` now. False for a creator that only lays
            out electrodes, which writes nothing.
        """
        self.gmsh_path = gmsh_path
        self.mesh_directory = mesh_directory
        self.elec_refinement = elec_refinement
        self.node_refinement = node_refinement
        self.attractor_distance = attractor_distance
        #: Zones (by index) the last prism mesh could not follow; see
        #: ``create_3d_mesh_with_topography``.
        self.unfollowed_zones: List[int] = []

        # Create output directory if it doesn't exist
        if create_directory:
            os.makedirs(mesh_directory, exist_ok=True)
    
    def create_electrode_grid(self,
                              x_positions: np.ndarray,
                              y_positions: np.ndarray,
                              z_positions: np.ndarray = None,
                              surface_elevation: callable = None) -> pd.DataFrame:
        """
        Create a grid of electrode positions.
        
        Parameters
        ----------
        x_positions : np.ndarray
            X coordinates of electrodes
        y_positions : np.ndarray
            Y coordinates of electrodes  
        z_positions : np.ndarray, optional
            Z coordinates of electrodes. If None, uses surface_elevation or 0
        surface_elevation : callable, optional
            Function that returns z given (x, y) coordinates
            
        Returns
        -------
        pd.DataFrame
            DataFrame with columns ['n', 'x', 'y', 'z'] for electrode positions
        """
        # Flatten inputs if they are 2D grids
        x_flat = np.array(x_positions).ravel()
        y_flat = np.array(y_positions).ravel()
        
        n_electrodes = len(x_flat)
        
        elec_df = pd.DataFrame({
            'n': np.arange(1, n_electrodes + 1, dtype=int),
            'x': x_flat,
            'y': y_flat,
            'z': np.zeros(n_electrodes)
        })
        
        if z_positions is not None:
            elec_df['z'] = np.array(z_positions).ravel()
        elif surface_elevation is not None:
            elec_df['z'] = [surface_elevation(x, y) for x, y in zip(x_flat, y_flat)]
        
        return elec_df.round(6)
    
    def create_surface_electrode_array(self,
                                       nx: int,
                                       ny: int,
                                       dx: float,
                                       dy: float,
                                       x_offset: float = 0.0,
                                       y_offset: float = 0.0,
                                       z: float = 0.0) -> pd.DataFrame:
        """
        Create a regular surface electrode array.
        
        Parameters
        ----------
        nx : int
            Number of electrodes in x direction
        ny : int
            Number of electrodes in y direction
        dx : float
            Electrode spacing in x direction (meters)
        dy : float
            Electrode spacing in y direction (meters)
        x_offset : float
            Starting x coordinate
        y_offset : float
            Starting y coordinate
        z : float or np.ndarray
            Z coordinate(s) for electrodes
            
        Returns
        -------
        pd.DataFrame
            Electrode positions with columns ['n', 'x', 'y', 'z']
        """
        x_coords = np.linspace(x_offset, x_offset + (nx - 1) * dx, nx)
        y_coords = np.linspace(y_offset, y_offset + (ny - 1) * dy, ny)
        
        # Create meshgrid
        X, Y = np.meshgrid(x_coords, y_coords)
        
        n_electrodes = nx * ny
        
        elec_df = pd.DataFrame({
            'n': np.arange(1, n_electrodes + 1, dtype=int),
            'x': X.ravel(),
            'y': Y.ravel(),
            'z': np.full(n_electrodes, z) if np.isscalar(z) else z.ravel()
        })
        
        return elec_df.round(6)
    
    def create_borehole_electrode_array(self,
                                        borehole_x: float,
                                        borehole_y: float,
                                        z_positions: np.ndarray,
                                        electrode_start_number: int = 1) -> pd.DataFrame:
        """
        Create electrode array for a single borehole.
        
        Parameters
        ----------
        borehole_x : float
            X coordinate of borehole
        borehole_y : float
            Y coordinate of borehole
        z_positions : np.ndarray
            Z coordinates of electrodes (negative for depth)
        electrode_start_number : int
            Starting electrode number
            
        Returns
        -------
        pd.DataFrame
            Electrode positions with columns ['n', 'x', 'y', 'z']
        """
        n_electrodes = len(z_positions)
        
        elec_df = pd.DataFrame({
            'n': np.arange(electrode_start_number, electrode_start_number + n_electrodes, dtype=int),
            'x': np.full(n_electrodes, borehole_x),
            'y': np.full(n_electrodes, borehole_y),
            'z': z_positions
        })
        
        return elec_df.round(6)
    
    def create_crosshole_electrode_array(self,
                                         borehole_positions: List[Tuple[float, float]],
                                         z_positions: np.ndarray) -> pd.DataFrame:
        """
        Create electrode arrays for multiple boreholes (crosshole setup).
        
        Parameters
        ----------
        borehole_positions : list of tuples
            List of (x, y) coordinates for each borehole
        z_positions : np.ndarray
            Z coordinates of electrodes in each borehole
            
        Returns
        -------
        pd.DataFrame
            Combined electrode positions for all boreholes
        """
        all_electrodes = []
        current_n = 1
        
        for bh_x, bh_y in borehole_positions:
            bh_elec = self.create_borehole_electrode_array(
                bh_x, bh_y, z_positions, electrode_start_number=current_n
            )
            all_electrodes.append(bh_elec)
            current_n += len(z_positions)
        
        return pd.concat(all_electrodes, ignore_index=True)
    
    def write_gmsh_geo_file(self,
                            geometry: Dict,
                            electrode_positions: pd.DataFrame,
                            output_name: str,
                            neumann_nodes: pd.DataFrame = None,
                            include_volume: bool = True) -> str:
        """
        Write a GMSH .geo file for the 3D mesh.
        
        Parameters
        ----------
        geometry : dict
            Dictionary containing geometry parameters:
            - 'length': length in x direction
            - 'width': width in y direction  
            - 'height': height in z direction
            - 'origin': (x, y, z) origin point (default: (0, 0, 0))
        electrode_positions : pd.DataFrame
            Electrode positions with columns ['n', 'x', 'y', 'z']
        output_name : str
            Base name for output files
        neumann_nodes : pd.DataFrame, optional
            Additional nodes for Neumann boundary conditions
        include_volume : bool
            Whether to include volume definition
            
        Returns
        -------
        str
            Path to the created .geo file
        """
        geo_file = os.path.join(self.mesh_directory, f'{output_name}.geo')
        
        # Extract geometry parameters
        length = geometry['length']
        width = geometry['width']
        height = geometry['height']
        origin = geometry.get('origin', (0, 0, 0))
        
        with open(geo_file, 'w', encoding='utf-8') as f:
            # Write header
            f.write("// 3D Mesh generated by PyHydroGeophysX\n")
            f.write(f"// Domain: {length} x {width} x {height} meters\n\n")
            
            # Write electrode nodes
            f.write("// Electrode nodes\n")
            point_id = 1
            for _, row in electrode_positions.iterrows():
                f.write(f"Point({point_id}) = {{{row['x']}, {row['y']}, {row['z']}, {self.elec_refinement}}};\n")
                point_id += 1
            
            n_electrodes = len(electrode_positions)
            
            # Write Neumann nodes if provided
            if neumann_nodes is not None:
                f.write("\n// Neumann boundary nodes\n")
                for _, row in neumann_nodes.iterrows():
                    f.write(f"Point({point_id}) = {{{row['x']}, {row['y']}, {row['z']}, {self.elec_refinement}}};\n")
                    point_id += 1
            
            n_total_special_points = point_id - 1
            
            # Write corner nodes for the box, numbered after the electrodes
            f.write("\n// Domain corner nodes\n")
            corner_start = max(501, n_total_special_points + 1)
            corners = [
                (origin[0], origin[1], origin[2]),
                (origin[0] + length, origin[1], origin[2]),
                (origin[0] + length, origin[1] + width, origin[2]),
                (origin[0], origin[1] + width, origin[2]),
                (origin[0], origin[1], origin[2] + height),
                (origin[0] + length, origin[1], origin[2] + height),
                (origin[0] + length, origin[1] + width, origin[2] + height),
                (origin[0], origin[1] + width, origin[2] + height),
            ]
            
            for i, (x, y, z) in enumerate(corners):
                f.write(f"Point({corner_start + i}) = {{{x}, {y}, {z}, {self.node_refinement}}};\n")
            
            # Write lines connecting corners
            f.write("\n// Lines\n")
            line_id = 1
            
            # Bottom face, top face and vertical lines, between corners 0-3 (bottom)
            # and 4-7 (top)
            edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                     (0, 4), (1, 5), (2, 6), (3, 7)]
            for p1, p2 in edges:
                f.write(f"Line({line_id}) = {{{corner_start + p1}, {corner_start + p2}}};\n")
                line_id += 1
            
            # Write line loops
            f.write("\n// Line Loops\n")
            line_loops = [
                [1, 2, 3, 4],      # Bottom face
                [5, 6, 7, 8],      # Top face
                [1, 10, -5, -9],   # Front face
                [2, 11, -6, -10],  # Right face
                [3, 12, -7, -11],  # Back face
                [4, 9, -8, -12]    # Left face
            ]
            
            for i, loop in enumerate(line_loops, 1):
                f.write(f"Line Loop({i}) = {{{loop[0]}, {loop[1]}, {loop[2]}, {loop[3]}}};\n")
            
            # Write surfaces
            f.write("\n// Surfaces\n")
            for i in range(1, 7):
                f.write(f"Plane Surface({i}) = {{{i}}};\n")
            
            # Write surface loop
            f.write("\n// Surface Loop\n")
            f.write("Surface Loop(1) = {1, 2, 3, 4, 5, 6};\n")
            
            # Write volume
            if include_volume:
                f.write("\n// Volume\n")
                f.write("Volume(1) = {1};\n")
                
                # Embed the electrodes: those on the top face in it (surface 2),
                # the rest in the volume. A point on the face embedded in the
                # volume comes out of Gmsh twice, one copy in no cell, with
                # flat tetrahedra between them.
                top = origin[2] + height
                tolerance = 1e-6 * max(length, width, height)
                on_top = [i + 1 for i, z in enumerate(electrode_positions['z'])
                          if abs(float(z) - top) <= tolerance]
                inside = sorted(set(range(1, n_electrodes + 1)) - set(on_top))
                if on_top:
                    f.write(f"\nPoint{{{', '.join(map(str, on_top))}}} In Surface{{2}};\n")
                if inside:
                    f.write(f"Point{{{', '.join(map(str, inside))}}} In Volume{{1}};\n")
            
            # Write attractor field for mesh refinement near electrodes
            f.write("\n// Mesh refinement fields\n")
            f.write("Field[1] = Attractor;\n")
            f.write(f"Field[1].NodesList = {{1:{n_total_special_points}}};\n")
            f.write("Field[2] = Threshold;\n")
            f.write("Field[2].IField = 1;\n")
            f.write(f"Field[2].LcMin = {self.elec_refinement};\n")
            f.write(f"Field[2].LcMax = {self.node_refinement};\n")
            f.write(f"Field[2].DistMin = {self.elec_refinement};\n")
            f.write(f"Field[2].DistMax = {self.attractor_distance};\n")
            f.write("Field[3] = Min;\n")
            f.write("Field[3].FieldsList = {2};\n")
            f.write("Background Field = 3;\n")
            f.write("Mesh.CharacteristicLengthExtendFromBoundary = 0;\n")
            
            # Write physical groups
            f.write("\n// Physical groups\n")
            f.write(f"Physical Point(99) = {{1:{n_total_special_points}}};\n")
            f.write("Physical Surface(1) = {1:6};\n")
            if include_volume:
                f.write("Physical Volume(2) = {1};\n")
        
        return geo_file
    
    def write_gmsh_geo_with_zones(self,
                                  geometry: Dict,
                                  electrode_positions: pd.DataFrame,
                                  output_name: str,
                                  zones: List[Dict],
                                  outer: float = 0.0) -> str:
        """Write a Gmsh ``.geo`` of the box domain with ``zones`` cut into it.

        With ``outer`` > 0 the box sits in a larger one reaching ``outer``
        further sideways and below, its cells growing from the box's size at
        the box to a sixth of ``outer``: the outer region, which carries the
        far boundary away from the electrodes.

        The same domain, electrodes and refinement as :meth:`write_gmsh_geo_file`,
        built with Gmsh's OpenCASCADE kernel, whose Boolean fragments split the
        domain along every zone face - a zone touching the ground or another
        zone included - and embed the electrodes wherever they lie. Entities are
        renumbered by the fragments, so electrodes and the outer faces are found
        again by position. Every volume is physical volume 2, the outer faces
        physical surface 1, the electrodes physical point 99, as in the plain
        domain.
        """
        geo_file = os.path.join(self.mesh_directory, f'{output_name}.geo')
        length, width, height = geometry['length'], geometry['width'], geometry['height']
        x0, y0, z0 = geometry.get('origin', (0, 0, 0))
        x1, y1, z1 = x0 + length, y0 + width, z0 + height
        eps = 1.0e-6 * max(length, width, height)
        boxes = []
        for zone in zones:
            zx0, zx1 = max(zone['x'][0], x0), min(zone['x'][1], x1)
            zy0, zy1 = max(zone['y'][0], y0), min(zone['y'][1], y1)
            zz0, zz1 = max(zone['z'][0], z0), min(zone['z'][1], z1)
            if min(zx1 - zx0, zy1 - zy0, zz1 - zz0) > 10 * eps:
                boxes.append((zx0, zy0, zz0, zx1 - zx0, zy1 - zy0, zz1 - zz0))
        outer = max(float(outer), 0.0)
        coarse = max(self.node_refinement, outer / 6.0)
        lines = [
            "// 3D Mesh generated by PyHydroGeophysX, with zones cut into the domain",
            f"// Domain: {length} x {width} x {height} meters, {len(boxes)} zone(s)"
            + (f", an outer region {outer:g} m beyond it" if outer else ""),
            'SetFactory("OpenCASCADE");',
            "Mesh.CharacteristicLengthExtendFromBoundary = 0;",
            f"Mesh.CharacteristicLengthMax = {coarse if outer else self.node_refinement};",
            f"Box(1) = {{{x0}, {y0}, {z0}, {length}, {width}, {height}}};",
        ]
        for number, box in enumerate(boxes, start=2):
            lines.append(f"Box({number}) = {{{', '.join(str(v) for v in box)}}};")
        domain = "Volume{1}"
        if outer:
            shell = len(boxes) + 2
            lines.append(f"Box({shell}) = {{{x0 - outer}, {y0 - outer}, {z0 - outer}, "
                         f"{length + 2 * outer}, {width + 2 * outer}, {height + outer}}};")
            domain = f"Volume{{1, {shell}}}"
            x0, y0, z0, x1, y1 = x0 - outer, y0 - outer, z0 - outer, x1 + outer, y1 + outer
        first = 1001
        for number, (_, row) in enumerate(electrode_positions.iterrows(), start=first):
            lines.append(f"Point({number}) = {{{row['x']}, {row['y']}, {row['z']}, "
                         f"{self.elec_refinement}}};")
        last = first + len(electrode_positions) - 1
        tools = [f"Volume{{2:{len(boxes) + 1}}};"] if boxes else []
        tools.append(f"Point{{{first}:{last}}};")
        lines.append(f"BooleanFragments{{ {domain}; Delete; }}{{ {' '.join(tools)} Delete; }}")
        lines.append("electrodes[] = {};")
        for _, row in electrode_positions.iterrows():
            x, y, z = float(row['x']), float(row['y']), float(row['z'])
            lines.append(f"electrodes[] += Point In BoundingBox{{{x - eps}, {y - eps}, {z - eps}, "
                         f"{x + eps}, {y + eps}, {z + eps}}};")
        lines.append("outer[] = {};")
        for lo, hi in (((x0, y0, z0), (x0, y1, z1)), ((x1, y0, z0), (x1, y1, z1)),
                       ((x0, y0, z0), (x1, y0, z1)), ((x0, y1, z0), (x1, y1, z1)),
                       ((x0, y0, z0), (x1, y1, z0)), ((x0, y0, z1), (x1, y1, z1))):
            lines.append("outer[] += Surface In BoundingBox{"
                         f"{lo[0] - eps}, {lo[1] - eps}, {lo[2] - eps}, "
                         f"{hi[0] + eps}, {hi[1] + eps}, {hi[2] + eps}}};")
        lines += [
            "Field[1] = Attractor;",
            "Field[1].NodesList = {electrodes[]};",
            "Field[2] = Threshold;",
            "Field[2].IField = 1;",
            f"Field[2].LcMin = {self.elec_refinement};",
            f"Field[2].LcMax = {self.node_refinement};",
            f"Field[2].DistMin = {self.elec_refinement};",
            f"Field[2].DistMax = {self.attractor_distance};",
            "Field[3] = Min;",
        ]
        if outer:
            # Fine around the electrodes, the box's size inside it, coarser
            # out to the outer region's edge.
            inner = geometry.get('origin', (0, 0, 0))
            lines += [
                "Field[2].StopAtDistMax = 1;",
                "Field[4] = Box;",
                f"Field[4].VIn = {self.node_refinement};",
                f"Field[4].VOut = {coarse};",
                f"Field[4].XMin = {inner[0]}; Field[4].XMax = {inner[0] + length};",
                f"Field[4].YMin = {inner[1]}; Field[4].YMax = {inner[1] + width};",
                f"Field[4].ZMin = {inner[2]}; Field[4].ZMax = {inner[2] + height};",
                f"Field[4].Thickness = {max(length, width)};",
                "Field[3].FieldsList = {2, 4};",
            ]
        else:
            lines.append("Field[3].FieldsList = {2};")
        lines += [
            "Background Field = 3;",
            "Physical Point(99) = {electrodes[]};",
            "Physical Surface(1) = {outer[]};",
            "Physical Volume(2) = Volume{:};",
        ]
        with open(geo_file, 'w', encoding='utf-8') as handle:
            handle.write("\n".join(lines) + "\n")
        return geo_file

    def generate_gmsh_mesh(self, geo_file: str, dimension: int = 3) -> str:
        """
        Call GMSH to generate mesh from .geo file.
        
        Parameters
        ----------
        geo_file : str
            Path to .geo file
        dimension : int
            Mesh dimension (2 or 3)
            
        Returns
        -------
        str
            Path to generated .msh file
        """
        msh_file = geo_file.replace('.geo', '.msh')
        
        try:
            subprocess.run(
                [self.gmsh_path, geo_file, f'-{dimension}', '-format', 'msh2'],
                check=True,
                capture_output=True
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"GMSH failed to generate mesh: {e.stderr.decode()}")
        except FileNotFoundError:
            raise RuntimeError(f"GMSH executable not found at: {self.gmsh_path}")
        
        return msh_file
    
    def convert_to_pygimli(self, msh_file: str, save_formats: List[str] = None) -> pg.Mesh:
        """
        Convert GMSH mesh to PyGIMLi format.
        
        Parameters
        ----------
        msh_file : str
            Path to .msh file
        save_formats : list of str, optional
            List of formats to save ('bms', 'vtk')
            
        Returns
        -------
        pg.Mesh
            PyGIMLi mesh object
        """
        if not GMSH_AVAILABLE:
            raise ImportError("readGmsh not available. Please install pygimli with gmsh support.")
        
        mesh = readGmsh(msh_file, verbose=True)
        
        if save_formats:
            base_name = msh_file.replace('.msh', '')
            if 'bms' in save_formats:
                mesh.save(f'{base_name}.bms')
            if 'vtk' in save_formats:
                mesh.exportVTK(f'{base_name}.vtk')
        
        return mesh
    
    def create_box_mesh(self,
                        length: float,
                        width: float,
                        height: float,
                        electrode_positions: pd.DataFrame,
                        output_name: str = 'box_mesh',
                        origin: Tuple[float, float, float] = (0, 0, 0),
                        neumann_nodes: pd.DataFrame = None,
                        zones: Optional[List[Dict]] = None,
                        outer: float = 0.0) -> pg.Mesh:
        """
        Create a complete 3D box mesh with embedded electrodes.

        With ``zones`` (boxes, see ``normalize_box_zones``) the zones are cut
        into the domain, so their faces are cell faces
        (:meth:`write_gmsh_geo_with_zones`), and with ``outer`` > 0 the box
        sits in a coarse outer region reaching that far beyond it, sideways
        and below.
        
        Parameters
        ----------
        length : float
            Box length in x direction (meters)
        width : float
            Box width in y direction (meters)
        height : float
            Box height in z direction (meters)
        electrode_positions : pd.DataFrame
            Electrode positions with columns ['n', 'x', 'y', 'z']
        output_name : str
            Base name for output files
        origin : tuple
            (x, y, z) origin point
        neumann_nodes : pd.DataFrame, optional
            Additional nodes for Neumann boundary conditions
            
        Returns
        -------
        pg.Mesh
            PyGIMLi 3D mesh
        """
        geometry = {
            'length': length,
            'width': width,
            'height': height,
            'origin': origin
        }
        
        # Write geo file
        if zones or outer > 0:
            geo_file = self.write_gmsh_geo_with_zones(
                geometry, electrode_positions, output_name, zones or [], outer=outer)
        else:
            geo_file = self.write_gmsh_geo_file(
                geometry, electrode_positions, output_name, neumann_nodes
            )
        
        # Generate mesh
        msh_file = self.generate_gmsh_mesh(geo_file)
        
        # Convert to PyGIMLi
        mesh = self.convert_to_pygimli(msh_file, save_formats=['bms', 'vtk'])
        
        return mesh
    
    def create_prism_mesh_from_2d(self,
                                  mesh2d: pg.Mesh,
                                  z_vector: np.ndarray,
                                  surface_marker: int = 1,
                                  subsurface_marker: int = 2) -> pg.Mesh:
        """
        Create a 3D prism mesh by extruding a 2D mesh along z-axis.

        Each triangle of the 2D mesh becomes a column of triangular prisms.

        Parameters
        ----------
        mesh2d : pg.Mesh
            2D triangular mesh in x-y plane
        z_vector : np.ndarray
            Z coordinates for extrusion (negative for depth)
        surface_marker : int
            Marker for surface/boundary cells
        subsurface_marker : int
            Marker for subsurface cells
            
        Returns
        -------
        pg.Mesh
            3D prism mesh
        """
        mesh = mt.createMesh3D(
            mesh2d, z_vector,
            pg.core.MARKER_BOUND_HOMOGEN_NEUMANN,
            pg.core.MARKER_BOUND_MIXED
        )
        
        return mesh
    
    def create_surface_mesh_with_topography(self,
                                            electrode_positions: pd.DataFrame,
                                            topography: callable = None,
                                            boundary_extension: float = 1.4,
                                            area: float = 0.4,
                                            quality: float = 34.3) -> pg.Mesh:
        """
        Create a 2D surface mesh suitable for 3D extension.
        
        Parameters
        ----------
        electrode_positions : pd.DataFrame
            Electrode positions with columns ['x', 'y', 'z']
        topography : callable, optional
            Function returning elevation for (x, y)
        boundary_extension : float
            Fraction to extend boundary (1.4 = 40% extension)
        area : float
            Maximum triangle area
        quality : float
            Mesh quality parameter
            
        Returns
        -------
        pg.Mesh
            2D surface mesh
        """
        # Get unique x-y positions
        xy_positions = electrode_positions[['x', 'y']].drop_duplicates().values
        
        # Create rectangle around electrodes
        rect = mt.createRectangle(pnts=xy_positions, minBBOffset=boundary_extension, marker=2)
        
        # Add electrode positions as nodes
        for pos in xy_positions:
            rect.createNode(*pos, 0)
        
        # Create mesh
        mesh = mt.createMesh(rect, quality=quality, area=area)
        
        return mesh
    
    def create_3d_mesh_with_topography(self,
                                        electrode_positions: pd.DataFrame,
                                        topography_data: np.ndarray = None,
                                        topography_func: callable = None,
                                        topography_x: np.ndarray = None,
                                        topography_y: np.ndarray = None,
                                        para_depth: float = 20.0,
                                        boundary_extension: float = 1.4,
                                        boundary_depth: float = 5.0,
                                        para_max_cell_size: float = 5.0,
                                        surface_quality: float = 34,
                                        mesh_quality: float = 1.3,
                                        dz_fine: float = 0.5,
                                        dz_coarse: float = 2.0,
                                        use_prism_mesh: bool = True,
                                        markers: Dict = None,
                                        zones: List[Dict] = None,
                                        outer_spreads: float = 0.0) -> pg.Mesh:
        """
        Create a 3D mesh that follows topography with electrode positions.
        
        This method creates meshes that respect surface topography, essential for
        accurate ERT forward modeling in areas with significant terrain variation.
        
        Parameters
        ----------
        electrode_positions : pd.DataFrame
            Electrode positions with columns ['n', 'x', 'y', 'z'].
            The 'z' values should represent surface elevations at electrode locations.
        topography_data : np.ndarray, optional
            2D array of surface elevations. Shape should be (ny, nx).
        topography_func : callable, optional
            Function that returns elevation for given (x, y) coordinates.
            Alternative to topography_data.
        topography_x : np.ndarray, optional
            X coordinates for topography_data grid
        topography_y : np.ndarray, optional
            Y coordinates for topography_data grid
        para_depth : float
            Depth of the parameter domain below surface (meters)
        boundary_extension : float
            Fraction to extend boundary beyond electrodes (1.4 = 40% extension)
        boundary_depth : float
            Additional depth for boundary region (meters)
        para_max_cell_size : float
            Maximum cell size in parameter domain (meters)
        surface_quality : float
            Quality parameter for surface mesh triangulation
        mesh_quality : float
            Quality parameter for 3D mesh generation
        dz_fine : float
            Fine vertical spacing in electrode region (meters)
        dz_coarse : float
            Coarse vertical spacing in boundary region (meters)
        use_prism_mesh : bool
            If True, creates prism mesh (efficient for layered structures).
            If False, uses tetrahedral mesh.
        markers : dict, optional
            Dictionary with depth ranges for different markers.
            Example: {'surface': (0, 5, 2), 'middle': (5, 15, 3), 'deep': (15, 30, 1)}
            Format: (min_depth, max_depth, marker_value)
        zones : list of dict, optional
            Boxes (see ``normalize_box_zones``) the prism mesh follows: their
            outlines go into its plan triangulation, and their tops and
            bottoms become layers. The layers follow the ground; inside a
            zone's outline they bend to meet its top and bottom at their
            elevation, so on sloping ground too the zone's faces are cell
            faces. A zone the layers cannot reach without squeezing one to a
            third of its thickness takes the cells whose centre lies inside
            it; ``unfollowed_zones`` lists those zones by index afterwards.
        outer_spreads : float
            With the prism mesh, an outer region (marker 1, not inverted)
            reaching this many times the domain's larger side beyond it,
            sideways and below, in cells growing outward, which carries the
            far boundary away from the electrodes. 0 keeps the narrow ring of
            earlier versions.

        Returns
        -------
        pg.Mesh
            3D mesh following topography
            
        Examples
        --------
        >>> creator = Mesh3DCreator(create_directory=False)
        >>> # Create electrodes on topographic surface
        >>> electrodes = creator.create_surface_electrode_array(
        ...     nx=10, ny=6, dx=5.0, dy=5.0
        ... )
        >>> def my_topo_function(x, y):
        ...     return 0.05 * x  # a plane rising 5 cm per metre along x
        >>> # Apply topography to electrodes
        >>> electrodes['z'] = my_topo_function(electrodes['x'], electrodes['y'])
        >>> # Create mesh
        >>> mesh = creator.create_3d_mesh_with_topography(  # doctest: +SKIP
        ...     electrode_positions=electrodes,
        ...     topography_func=my_topo_function,
        ...     para_depth=20.0
        ... )
        """
        from scipy.interpolate import RegularGridInterpolator, interp2d

        # Get electrode bounds
        x_min, x_max = electrode_positions['x'].min(), electrode_positions['x'].max()
        y_min, y_max = electrode_positions['y'].min(), electrode_positions['y'].max()
        
        # Calculate boundary extension
        dx = x_max - x_min
        dy = y_max - y_min
        ext_x = dx * (boundary_extension - 1) / 2
        ext_y = dy * (boundary_extension - 1) / 2
        
        # Extended domain bounds
        x_min_ext = x_min - ext_x
        x_max_ext = x_max + ext_x
        y_min_ext = y_min - ext_y
        y_max_ext = y_max + ext_y
        
        # Create topography interpolator if data is provided
        if topography_func is None and topography_data is not None:
            if topography_x is None or topography_y is None:
                raise ValueError("topography_x and topography_y must be provided with topography_data")
            
            topo_interpolator = RegularGridInterpolator(
                (topography_y, topography_x), topography_data,
                method='linear', bounds_error=False,
                fill_value=np.mean(electrode_positions['z'])
            )
            topography_func = lambda x, y: topo_interpolator((y, x))
        
        # If no topography provided, use electrode z values to create one
        if topography_func is None:
            from scipy.interpolate import LinearNDInterpolator
            points = electrode_positions[['x', 'y']].values
            z_vals = electrode_positions['z'].values
            topo_interp = LinearNDInterpolator(points, z_vals, fill_value=np.mean(z_vals))
            topography_func = lambda x, y: topo_interp(x, y)
        
        # Get surface elevations
        z_surface = electrode_positions['z'].values
        z_max = np.max(z_surface)
        z_min_surface = np.min(z_surface)
        z_bottom = z_min_surface - para_depth - boundary_depth
        
        if use_prism_mesh:
            return self._create_prism_mesh_with_topography(
                electrode_positions=electrode_positions,
                topography_func=topography_func,
                x_bounds=(x_min_ext, x_max_ext),
                y_bounds=(y_min_ext, y_max_ext),
                z_max=z_max,
                z_bottom=z_bottom,
                para_depth=para_depth,
                boundary_depth=boundary_depth,
                surface_quality=surface_quality,
                para_max_cell_size=para_max_cell_size,
                dz_fine=dz_fine,
                dz_coarse=dz_coarse,
                markers=markers,
                zones=zones,
                outer_spreads=outer_spreads,
            )
        else:
            return self._create_tetrahedral_mesh_with_topography(
                electrode_positions=electrode_positions,
                topography_func=topography_func,
                para_depth=para_depth,
                para_max_cell_size=para_max_cell_size,
                mesh_quality=mesh_quality
            )
    
    def _create_prism_mesh_with_topography(self,
                                            electrode_positions: pd.DataFrame,
                                            topography_func: callable,
                                            x_bounds: Tuple[float, float],
                                            y_bounds: Tuple[float, float],
                                            z_max: float,
                                            z_bottom: float,
                                            para_depth: float,
                                            boundary_depth: float,
                                            surface_quality: float,
                                            para_max_cell_size: float,
                                            dz_fine: float,
                                            dz_coarse: float,
                                            markers: Dict = None,
                                            zones: List[Dict] = None,
                                            outer_spreads: float = 0.0) -> pg.Mesh:
        """Create prism mesh with topography (internal method)."""
        from ._mesh_3d_builder import normalize_box_zones

        zones = normalize_box_zones(zones) if zones else None

        # Get unique x-y positions
        xy_positions = electrode_positions[['x', 'y']].drop_duplicates().values

        # Create rectangle around electrodes: 40 % of the array's extent beyond
        # it on each side. A single line has no width, so it gets that margin
        # of its length on both sides of it.
        lower = xy_positions.min(axis=0)
        upper = xy_positions.max(axis=0)
        span = upper - lower
        span = np.where(span > 1e-9 * max(float(span.max()), 1.0), span, span.max())
        plan_lower, plan_upper = lower - 0.4 * span, upper + 0.4 * span
        outer_reach = float(outer_spreads) * float(np.max(plan_upper - plan_lower))
        rect = mt.createRectangle(
            start=plan_lower,
            end=plan_upper,
            marker=2
        )

        # Add electrode positions as nodes
        for pos in xy_positions:
            rect.createNode(*pos, 0)
        # Zone outlines in plan: edges the triangulation must keep. A marked
        # edge survives Triangle; the mark is cleared once the mesh is built.
        _add_zone_outlines(rect, zones)

        # Create 2D mesh
        mesh2d = mt.createMesh(rect, quality=surface_quality, area=para_max_cell_size)
        for boundary in mesh2d.boundaries():
            if boundary.marker() == _ZONE_EDGE:
                boundary.setMarker(0)
        
        # Add boundary region: the outer region when it reaches out, coarse
        # triangles as on the ERT page's mesh; otherwise PyGIMLi's 10 m ring.
        if outer_reach > 0:
            mesh2d_with_bnd = mt.appendTriangleBoundary(
                mesh2d, xbound=float(outer_reach), ybound=float(outer_reach),
                isSubSurface=False, marker=1, quality=20.0)
        else:
            mesh2d_with_bnd = mt.appendTriangleBoundary(
                mesh2d, boundary=boundary_depth, isSubSurface=False, marker=1
            )
        
        # Create z-discretization vector: fine layers from the ground, where the
        # electrodes are, to the parameter depth, coarse ones below it. The top
        # fifth of the depth used to be coarse, so a 2 m array sat on one 2 m
        # layer and its Wenner readings over a 2 m layer came out 13 % low.
        z_fine_layers = np.arange(0.0, para_depth, dz_fine)
        z_bot_layers = np.arange(z_fine_layers[-1] if len(z_fine_layers) > 0 else para_depth,
                                 para_depth + boundary_depth + 0.1, dz_coarse)

        z_vec_relative = -np.concatenate([
            z_fine_layers,
            z_bot_layers[1:] if len(z_bot_layers) > 1 else []
        ])
        z_vec_relative = _with_zone_layers(z_vec_relative, zones, topography_func, z_max,
                                           dz_fine)
        if outer_reach > 0:
            from ._mesh_3d_builder import graded_offsets

            deepest = -float(np.min(z_vec_relative))
            z_vec_relative = np.r_[z_vec_relative,
                                   -(deepest + graded_offsets(dz_coarse, outer_reach)[1:])]

        # Create 3D prism mesh
        mesh3d = mt.createMesh3D(
            mesh2d_with_bnd, z_vec_relative,
            pg.core.MARKER_BOUND_HOMOGEN_NEUMANN,
            pg.core.MARKER_BOUND_MIXED
        )
        
        # Apply topography: a node lies its layer's depth below the ground
        # above it (z is that depth, negative), the ground taken once per plan
        # column - except inside a zone's outline, where the layers bend so
        # that the zone's top and bottom lie at their elevation all across it.
        nodes = mesh3d.nodes()
        xyz = np.asarray([[node.x(), node.y(), node.z()] for node in nodes], dtype=float)
        columns, column = np.unique(xyz[:, :2], axis=0, return_inverse=True)
        column = np.asarray(column).reshape(-1)
        ground = np.full(len(columns), float(z_max))
        for index, (x, y) in enumerate(columns):
            try:
                surface_z = float(topography_func(x, y))
            except Exception:
                continue
            if not np.isnan(surface_z):
                ground[index] = surface_z
        depth = xyz[:, 2].copy()
        self.unfollowed_zones = []
        if zones:
            z_rel = np.asarray(z_vec_relative, dtype=float)
            plan = np.asarray(rect.positions(), dtype=float)[:, :2]
            bounds = (plan[:, 0].min(), plan[:, 0].max(), plan[:, 1].min(), plan[:, 1].max())
            bent, self.unfollowed_zones = _zone_conforming_depths(
                columns, ground, z_rel, zones, topography_func, z_max, bounds, dz_fine)
            if bent:
                row = np.full(len(columns), -1, dtype=int)
                row[list(bent)] = np.arange(len(bent))
                table = np.vstack(list(bent.values()))
                moved = np.flatnonzero(row[column] >= 0)
                layer = np.argmin(np.abs(depth[moved, None] - z_rel[None, :]), axis=1)
                hit = np.abs(z_rel[layer] - depth[moved]) <= 1.0e-6
                moved, layer = moved[hit], layer[hit]
                depth[moved] = table[row[column[moved]], layer]
        for node, value in zip(nodes, ground[column] + depth):
            node.setPos(pg.Pos(node.x(), node.y(), float(value)))

        # Set markers based on depth if provided
        if markers is not None:
            for c in mesh3d.cells():
                cell_x = c.center().x()
                cell_y = c.center().y()
                cell_z = c.center().z()
                
                # Get local surface elevation
                try:
                    surface_z = float(topography_func(cell_x, cell_y))
                    if np.isnan(surface_z):
                        surface_z = z_max
                except Exception:
                    surface_z = z_max
                
                depth = surface_z - cell_z  # Positive depth below surface
                
                # Assign marker based on depth ranges
                for name, (d_min, d_max, marker) in markers.items():
                    if d_min <= depth < d_max:
                        c.setMarker(marker)
                        break
        else:
            # Default: mark boundary cells
            for c in mesh3d.cells():
                cell_x = c.center().x()
                cell_y = c.center().y()
                cell_z = c.center().z()
                
                try:
                    surface_z = float(topography_func(cell_x, cell_y))
                    if np.isnan(surface_z):
                        surface_z = z_max
                except Exception:
                    surface_z = z_max
                
                depth = surface_z - cell_z
                
                # Mark boundary region: above the ground, below the depth,
                # and the outer region beyond the plan rectangle
                beyond = outer_reach > 0 and not (
                    plan_lower[0] - 1e-9 <= cell_x <= plan_upper[0] + 1e-9
                    and plan_lower[1] - 1e-9 <= cell_y <= plan_upper[1] + 1e-9)
                if depth < 0 or depth > para_depth or beyond:
                    c.setMarker(1)
                else:
                    c.setMarker(2)

        # The plan rectangle's edges come through as marked faces between
        # inverted cells, where PyGIMLi would cut the smoothness.
        from ._mesh_3d_builder import clear_inner_face_markers
        clear_inner_face_markers(mesh3d)
        return mesh3d
    
    def _create_tetrahedral_mesh_with_topography(self,
                                                  electrode_positions: pd.DataFrame,
                                                  topography_func: callable,
                                                  para_depth: float,
                                                  para_max_cell_size: float,
                                                  mesh_quality: float) -> pg.Mesh:
        """Create tetrahedral mesh with topography using PyGIMLi PLC (internal method)."""
        from pygimli.physics import ert

        # Create sensor array
        sensors = electrode_positions[['x', 'y', 'z']].values
        
        # Create ERT data container (just for mesh generation)
        data = ert.createData(sensors, schemeName='dd')
        
        # Create 3D PLC mesh
        plc = mt.createParaMeshPLC3D(
            data,
            paraDepth=para_depth,
            paraMaxCellSize=para_max_cell_size,
            surfaceMeshQuality=34
        )
        
        # Generate mesh
        mesh = mt.createMesh(plc, quality=mesh_quality)
        
        return mesh
    
    def apply_topography_to_electrodes(self,
                                        electrode_positions: pd.DataFrame,
                                        topography_data: np.ndarray = None,
                                        topography_func: callable = None,
                                        topography_x: np.ndarray = None,
                                        topography_y: np.ndarray = None) -> pd.DataFrame:
        """
        Apply topography elevation to electrode positions.
        
        Parameters
        ----------
        electrode_positions : pd.DataFrame
            Electrode positions with columns ['n', 'x', 'y', 'z']
        topography_data : np.ndarray, optional
            2D array of surface elevations
        topography_func : callable, optional
            Function that returns elevation for (x, y)
        topography_x : np.ndarray, optional
            X coordinates for topography grid
        topography_y : np.ndarray, optional
            Y coordinates for topography grid
            
        Returns
        -------
        pd.DataFrame
            Updated electrode positions with z from topography
        """
        from scipy.interpolate import RegularGridInterpolator
        
        electrodes = electrode_positions.copy()
        
        if topography_func is not None:
            electrodes['z'] = [topography_func(x, y) 
                               for x, y in zip(electrodes['x'], electrodes['y'])]
        elif topography_data is not None:
            if topography_x is None or topography_y is None:
                raise ValueError("topography_x and topography_y required with topography_data")
            
            interp = RegularGridInterpolator(
                (topography_y, topography_x), topography_data,
                method='linear', bounds_error=False,
                fill_value=np.mean(topography_data)
            )
            electrodes['z'] = interp(electrodes[['y', 'x']].values)
        
        return electrodes
    
    def visualize_mesh(self, mesh_or_path: Union[pg.Mesh, str], 
                       show_edges: bool = True,
                       show_electrodes: bool = True,
                       electrode_positions: pd.DataFrame = None,
                       cmap: str = 'RdBu',
                       **kwargs) -> None:
        """
        Visualize the 3D mesh using PyVista.
        
        Parameters
        ----------
        mesh_or_path : pg.Mesh or str
            PyGIMLi mesh or path to VTK file
        show_edges : bool
            Whether to show mesh edges
        show_electrodes : bool
            Whether to show electrode positions
        electrode_positions : pd.DataFrame, optional
            Electrode positions to display
        cmap : str
            Colormap for visualization
        **kwargs
            Additional arguments passed to pv.Plotter
        """
        if not PYVISTA_AVAILABLE:
            raise ImportError("PyVista is required for visualization. Install with: pip install pyvista")
        
        pv.set_plot_theme("document")
        
        if isinstance(mesh_or_path, str):
            mesh = pv.read(mesh_or_path)
        else:
            # Convert PyGIMLi mesh to VTK file temporarily
            temp_vtk = os.path.join(self.mesh_directory, '_temp_viz.vtk')
            mesh_or_path.exportVTK(temp_vtk)
            mesh = pv.read(temp_vtk)
        
        plotter = pv.Plotter(**kwargs)
        plotter.add_mesh(
            mesh, 
            show_edges=show_edges, 
            cmap=cmap,
            **{k: v for k, v in kwargs.items() if k not in ['notebook']}
        )
        
        if show_electrodes and electrode_positions is not None:
            points = electrode_positions[['x', 'y', 'z']].values
            plotter.add_points(points, color='red', point_size=10)
        
        plotter.show_bounds(
            mesh=mesh, 
            grid='back', 
            location='outer', 
            ticks='both',
            font_size=12
        )
        
        plotter.show()


# ---------------------------------------------------------------------------
# create 3d ert mesh from modflow
# ---------------------------------------------------------------------------
def create_3d_ert_mesh_from_modflow(model_grid: Dict,
                                    electrode_positions: pd.DataFrame,
                                    output_name: str = 'ert_3d_mesh',
                                    mesh_directory: str = './mesh_output',
                                    refinement_factor: float = 1.0) -> pg.Mesh:
    """
    Create a 3D ERT mesh compatible with MODFLOW grid structure.
    
    Parameters
    ----------
    model_grid : dict
        MODFLOW grid information containing:
        - 'nrow': number of rows
        - 'ncol': number of columns  
        - 'nlay': number of layers
        - 'delr': row spacing
        - 'delc': column spacing
        - 'top': top elevation array
        - 'botm': bottom elevation array
    electrode_positions : pd.DataFrame
        Electrode positions with columns ['n', 'x', 'y', 'z']
    output_name : str
        Base name for output files
    mesh_directory : str
        Directory for output files
    refinement_factor : float
        Factor for mesh refinement (smaller = finer mesh)
        
    Returns
    -------
    pg.Mesh
        3D mesh suitable for ERT forward modeling
    """
    # Calculate domain dimensions
    length = model_grid['ncol'] * model_grid['delr']
    width = model_grid['nrow'] * model_grid['delc']
    
    top_elevation = np.max(model_grid['top'])
    bot_elevation = np.min(model_grid['botm'])
    height = top_elevation - bot_elevation
    
    # Create mesh creator with appropriate refinement
    creator = Mesh3DCreator(
        mesh_directory=mesh_directory,
        elec_refinement=0.05 * refinement_factor,
        node_refinement=0.1 * refinement_factor,
        attractor_distance=0.3 * refinement_factor
    )
    
    # Create the mesh
    mesh = creator.create_box_mesh(
        length=length,
        width=width,
        height=height,
        electrode_positions=electrode_positions,
        output_name=output_name,
        origin=(0, 0, bot_elevation)
    )
    
    return mesh


# ---------------------------------------------------------------------------
# interpolate modflow to 3d mesh
# ---------------------------------------------------------------------------
def interpolate_modflow_to_3d_mesh(mesh: pg.Mesh,
                                   modflow_data: np.ndarray,
                                   model_grid: Dict,
                                   method: str = 'nearest') -> np.ndarray:
    """
    Interpolate MODFLOW 3D data to mesh cell centers.
    
    Parameters
    ----------
    mesh : pg.Mesh
        PyGIMLi 3D mesh
    modflow_data : np.ndarray
        3D array of MODFLOW data (nlay, nrow, ncol)
    model_grid : dict
        MODFLOW grid information
    method : str
        Interpolation method ('nearest', 'linear')
        
    Returns
    -------
    np.ndarray
        Interpolated values at mesh cell centers
    """
    from scipy.interpolate import RegularGridInterpolator

    # Get mesh cell centers
    cell_centers = np.array(mesh.cellCenters())
    
    # Create MODFLOW grid coordinates
    nlay, nrow, ncol = modflow_data.shape
    
    # X coordinates (column centers)
    x_coords = np.arange(0.5, ncol) * model_grid['delr']
    # Y coordinates (row centers)
    y_coords = np.arange(0.5, nrow) * model_grid['delc']
    # Z coordinates (layer centers) - need to handle variable thickness
    z_coords = np.zeros(nlay)
    for k in range(nlay):
        if k == 0:
            z_coords[k] = (model_grid['top'].mean() + model_grid['botm'][k].mean()) / 2
        else:
            z_coords[k] = (model_grid['botm'][k-1].mean() + model_grid['botm'][k].mean()) / 2
    
    # Create interpolator
    # Note: Need to flip data axes to match coordinate order
    interpolator = RegularGridInterpolator(
        (z_coords[::-1], y_coords, x_coords),
        modflow_data[::-1, :, :],
        method=method,
        bounds_error=False,
        fill_value=np.nan
    )
    
    # Interpolate to mesh cell centers
    mesh_values = interpolator(cell_centers[:, [2, 1, 0]])
    
    return mesh_values


# ---------------------------------------------------------------------------
# create 3d ert data container
# ---------------------------------------------------------------------------
def create_3d_ert_data_container(electrode_positions: pd.DataFrame,
                                 scheme: str = 'dd',
                                 dimension: int = 3) -> pg.DataContainer:
    """
    Create a 3D ERT data container for forward modeling.
    
    Parameters
    ----------
    electrode_positions : pd.DataFrame
        Electrode positions with columns ['x', 'y', 'z']
    scheme : str
        Measurement scheme ('dd' for dipole-dipole, 'wa' for Wenner-alpha, etc.)
    dimension : int
        Dimension for geometric factor calculation (should be 3 for 3D)
        
    Returns
    -------
    pg.DataContainer
        ERT data container with electrode positions and measurement scheme
    """
    from pygimli.physics import ert

    # Create sensor positions array
    sensors = electrode_positions[['x', 'y', 'z']].values

    # A scheme is laid along a line, so it is built on each line the
    # electrodes form (survey_lines) and put together. Built on all of them in
    # their order, a grid's "Wenner" quadrupoles ran from the end of one row
    # into the next, with negative geometric factors.
    lines = survey_lines(sensors)
    if not lines:
        data = ert.createData(sensors, schemeName=scheme)
    else:
        data = pg.DataContainerERT()
        for position in sensors:
            data.createSensor(pg.Pos(*[float(v) for v in position]))
        rows = []
        for line in lines:
            part = ert.createData(sensors[line], schemeName=scheme)
            index = np.asarray([np.asarray(part[key], dtype=int) for key in "abmn"])
            rows.append(np.where(index >= 0, line[np.maximum(index, 0)], -1))
        quads = np.unique(np.hstack(rows).T, axis=0)
        data.resize(len(quads))
        for column, key in enumerate("abmn"):
            data.set(key, pg.Vector(quads[:, column].astype(float)))
        data.set("valid", pg.Vector(np.ones(len(quads))))

    # Calculate 3D geometric factors
    data['k'] = ert.geometricFactors(data, dim=dimension)

    return data


def survey_lines(positions: Any, min_count: int = 4) -> List[np.ndarray]:
    """The lines the electrodes form, as arrays of their indices in order.

    The electrodes are walked in the order given: a line goes on while each
    step keeps the direction and, within a half, the length of its first
    one - the rows of a surface grid, a profile, each borehole of a
    crosshole array. On the surface the direction and length are taken in
    plan, so a row over a hill stays one line where the ground turns. When
    the lines are parallel rows of the same count, their columns are lines
    too, so a grid is surveyed both ways. Lines with fewer than
    ``min_count`` electrodes are left out; an empty list means the
    electrodes form no line.

    >>> grid = [(x, y, 0.0) for y in (0.0, 2.0, 4.0) for x in (0.0, 2.0, 4.0, 6.0)]
    >>> [line.tolist() for line in survey_lines(grid)]
    [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    >>> len(survey_lines([(x, y, 0.0) for y in range(4) for x in range(5)]))
    9
    """
    points = np.asarray(positions, dtype=float).reshape(len(positions), -1)
    if points.shape[1] == 3:
        # A step more horizontal than vertical follows the ground: its plan
        # part. A borehole's steps are vertical and kept whole.
        horizontal = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
        steps = np.diff(points, axis=0)
        steps[horizontal > np.abs(steps[:, 2]), 2] = 0.0
    else:
        steps = np.diff(points, axis=0)
    runs: List[List[int]] = []
    run = [0] if len(points) else []
    for index in range(1, len(points)):
        step = steps[index - 1]
        if len(run) >= 2:
            first = steps[run[0]]
            length, first_length = np.linalg.norm(step), np.linalg.norm(first)
            same = (first_length > 0 and length > 0
                    and np.dot(step, first) / (length * first_length) > 0.99
                    and 0.5 * first_length <= length <= 1.5 * first_length)
            if not same:
                runs.append(run)
                run = []
        run.append(index)
    if run:
        runs.append(run)
    lines = [np.asarray(run, dtype=int) for run in runs if len(run) >= min_count]
    if len(lines) == len(runs) and len(lines) >= min_count and len({len(r) for r in runs}) == 1:
        # Parallel rows of a grid: their columns as cross lines.
        direction = steps[lines[0][0]]
        across = points[lines[1][0]] - points[lines[0][0]]
        if len(across) == 3 and np.linalg.norm(across[:2]) > abs(across[2]):
            across[2] = 0.0
        if abs(np.dot(direction, across)) < 0.01 * np.linalg.norm(direction) * np.linalg.norm(across):
            table = np.vstack(lines)
            lines += [table[:, column] for column in range(table.shape[1])]
    return lines


# ---------------------------------------------------------------------------
# export electrodes to csv
# ---------------------------------------------------------------------------
def export_electrodes_to_csv(electrode_positions: pd.DataFrame,
                             output_path: str,
                             include_neumann: pd.DataFrame = None) -> None:
    """
    Export electrode positions to CSV file.
    
    Parameters
    ----------
    electrode_positions : pd.DataFrame
        Electrode positions
    output_path : str
        Path for output CSV file
    include_neumann : pd.DataFrame, optional
        Additional Neumann boundary nodes to include
    """
    if include_neumann is not None:
        all_electrodes = pd.concat([electrode_positions, include_neumann], ignore_index=True)
    else:
        all_electrodes = electrode_positions
    
    all_electrodes.to_csv(output_path, index=False)


# Public studio-oriented builders promoted from qt_apps. The private sibling
# keeps this already-large module navigable; this file is the canonical path.
from ._mesh_3d_builder import (  # noqa: E402
    E4D_DEFAULTS,
    E4D_ENGINE,
    FILE_ARRAY,
    OUTER_SPREADS,
    SENSOR_GROUND,
    ZONE_MARKER_START,
    apply_zone_markers,
    box_zone_owner,
    build_electrodes,
    buried_electrodes,
    clear_inner_face_markers,
    mark_far_field,
    create_structured_mesh,
    e4d_configuration,
    find_gmsh_binary,
    generate_mesh,
    mesh_summary,
    normalize_box_zones,
    read_sensor_table,
    save_outputs,
    sensor_spacing,
    surface_array,
    topography_function,
    zone_region,
)
