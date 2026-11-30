"""
Mesh utilities for geophysical modeling and inversion.
"""
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pygimli as pg
import pygimli.meshtools as mt
from scipy import ndimage
from scipy.interpolate import griddata, interp1d
from scipy.signal import savgol_filter


# ---------------------------------------------------------------------------
# create mesh from layers
# ---------------------------------------------------------------------------
def create_mesh_from_layers(surface: np.ndarray,
                          line1: np.ndarray,
                          line2: np.ndarray,
                          bottom_depth: Optional[float] = None,
                          quality: float = 28,
                          area: float = 40, *,
                          bottom_elevation: Optional[float] = None,
                          markers: Optional[List[int]] = None,
                          region_areas: Sequence[float] = (0.1, 1.0, 2.0),
                          ) -> Tuple[pg.Mesh, np.ndarray, np.ndarray, pg.Mesh]:
    """
    Create mesh from layer boundaries and get cell centers and markers.
    
    Args:
        surface: Surface coordinates [[x,z],...] 
        line1: First layer boundary coordinates 
        line2: Second layer boundary coordinates 
        bottom_depth: Legacy alias for bottom_elevation. Supply only one of them.
        bottom_elevation: Absolute bottom elevation in the input datum (default
            30.0 when neither argument is supplied), below both interfaces.
        markers: Three integer region markers, from top to bottom (default [2, 3, 2]).
        quality: Mesh quality parameter
        area: Maximum cell area
        region_areas: Maximum cell area of each region, top to bottom.

    Returns:
        tuple: ``(mesh, mesh_centers, markers, geom)``:

        - mesh: PyGIMLI mesh
        - mesh_centers: Array of cell center coordinates
        - markers: Array of cell markers
        - geom: Geometry used to generate the mesh
    """
    if bottom_depth is not None and bottom_elevation is not None:
        raise ValueError("Supply only one of bottom_depth and bottom_elevation")
    bottom_elev = bottom_elevation if bottom_elevation is not None else bottom_depth
    bottom_elev = 30.0 if bottom_elev is None else float(bottom_elev)
    surface, line1, line2 = (np.asarray(points, dtype=float) for points in (surface, line1, line2))
    for points in (surface, line1, line2):
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("Boundaries must be finite (n, 2) coordinate arrays with n >= 2")
        if np.any(np.diff(points[:, 0]) <= 0):
            raise ValueError("Boundary x coordinates must be strictly increasing")
    if not np.isfinite(bottom_elev) or bottom_elev >= np.min(line2[:, 1]):
        raise ValueError("Bottom elevation must lie below the lower interface")
    region_markers = [2, 3, 2] if markers is None else list(markers)
    if len(region_markers) != 3 or any(not isinstance(m, (int, np.integer)) for m in region_markers):
        raise ValueError("markers must contain three integers, ordered top to bottom")
    
    # Create reversed lines for polygon creation
    line1r = line1.copy()
    line1r[:,0] = np.flip(line1[:,0])
    line1r[:,1] = np.flip(line1[:,1])
    
    line2r = line2.copy()
    line2r[:,0] = np.flip(line2[:,0])
    line2r[:,1] = np.flip(line2[:,1])
    
    # Create surface layer
    layer1 = mt.createPolygon(np.vstack((surface, line1r)),
                             isClosed=True,
                             marker=int(region_markers[0]),
                             boundaryMarker=1,
                             interpolate='linear', 
                             area=float(region_areas[0]))
    # Only the surface is a free boundary; do not mark the layer's side and
    # interface edges as surface boundaries when closing the polygon.
    for edge in list(layer1.boundaries())[:len(surface) - 1]:
        edge.setMarker(-1)
    
    # Create middle layer
    Gline1 = mt.createPolygon(np.vstack((line1, line2r)),
                             isClosed=True, 
                             marker=int(region_markers[1]),
                             boundaryMarker=1,
                             interpolate='linear', 
                             area=float(region_areas[1]))
    
    # Create bottom boundary
    Gline2 = mt.createPolygon([[surface[0,0], surface[0,1]],
                              [line2[0,0], bottom_elev],
                              [line2[-1,0], bottom_elev],
                              [surface[-1,0], surface[-1,1]]],
                             isClosed=False, 
                             marker=int(region_markers[2]),
                             boundaryMarker=1,
                             interpolate='linear', 
                             area=float(region_areas[2]))
    
    # Create bottom layer
    layer2 = mt.createPolygon(np.vstack((line2r,
                                        [[line2[0,0], bottom_elev],
                                         [line2[-1,0], bottom_elev]])),
                             isClosed=True, 
                             marker=int(region_markers[2]),
                             area=float(region_areas[2]), 
                             boundaryMarker=1)
    
    # Combine all geometries
    geom = layer1 + layer2 + Gline1 + Gline2
    
    # Create mesh
    mesh = mt.createMesh(geom, quality=quality, area=area)
    
    # Get cell centers and markers
    mesh_centers = np.array(mesh.cellCenters())
    markers = np.array(mesh.cellMarkers())
    
    return mesh, mesh_centers, markers,geom







# ---------------------------------------------------------------------------
# extract velocity interface
# ---------------------------------------------------------------------------
def extract_velocity_interface(
    mesh: Any,
    velocity_data: Any,
    threshold: Any = 1200,
    interval: Any = 4.0,
    x_min: Any = None,
    x_max: Any = None,
) -> Any:
    """
    Extract the interface where velocity equals the threshold value.
    
    Parameters:
    mesh - The PyGIMLi mesh
    velocity_data - The velocity values
    threshold - The velocity value defining the interface (default: 1200)
    interval - The binning interval for extracting the interface (default: 4.0)
    x_min - Optional: minimum x-coordinate for the range (default: None, uses mesh data)
    x_max - Optional: maximum x-coordinate for the range (default: None, uses mesh data)
    
    Returns:
    x_dense, z_dense - Arrays with x and z coordinates of the smooth interface
    """
    x_dense, z_dense, _ = _velocity_interface(mesh, velocity_data, threshold, interval,
                                              x_min, x_max)
    return x_dense, z_dense


def _velocity_interface(mesh: Any, velocity_data: Any, threshold: Any, interval: Any,
                        x_min: Any = None, x_max: Any = None) -> Any:
    """The threshold crossing, smoothed, and the points it was fitted to.

    Shared by :func:`extract_velocity_interface` and
    :func:`PyHydroGeophysX.Geophy_modular.seismic_processor.extract_velocity_structure`,
    which carried the same 110 lines. Returns ``(x_dense, z_dense, points)``;
    ``points`` holds ``raw_x`` and ``raw_z`` (the per-bin crossings, extended to
    both ends of the range) and the ``min_x``/``max_x`` actually used.
    """
    # Get cell centers
    cell_centers = mesh.cellCenters()
    x_coords = cell_centers[:, 0]
    z_coords = cell_centers[:, 1]
    
    # Get x-range for complete boundary if not provided
    if x_min is None:
        x_min = np.min(x_coords)
    if x_max is None:
        x_max = np.max(x_coords)
    
    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("interval must be finite and positive")

    # Create bins across the entire x-range
    x_bins = np.arange(x_min, x_max + interval, interval)
    
    # Arrays to store interface points
    interface_x = []
    interface_z = []
    
    # For each bin, find the velocity interface
    for i in range(len(x_bins) - 1):
        # Get all cells in this x-range
        bin_indices = np.where((x_coords >= x_bins[i]) & (x_coords < x_bins[i + 1]))[0]
        
        if len(bin_indices) > 0:
            # Get velocity values and depths for this bin
            bin_velocities = velocity_data[bin_indices]
            bin_depths = z_coords[bin_indices]
            
            # Sort by depth
            sort_indices = np.argsort(bin_depths)
            bin_velocities = bin_velocities[sort_indices]
            bin_depths = bin_depths[sort_indices]
            
            # Find where velocity crosses the threshold
            for j in range(1, len(bin_velocities)):
                if (bin_velocities[j - 1] < threshold and bin_velocities[j] >= threshold) or \
                   (bin_velocities[j - 1] >= threshold and bin_velocities[j] < threshold):
                    # Linear interpolation for exact interface depth
                    v1 = bin_velocities[j - 1]
                    v2 = bin_velocities[j]
                    z1 = bin_depths[j - 1]
                    z2 = bin_depths[j]
                    
                    # Calculate the interpolated z-value where velocity = threshold
                    ratio = (threshold - v1) / (v2 - v1)
                    interface_depth = z1 + ratio * (z2 - z1)
                    
                    interface_x.append((x_bins[i] + x_bins[i + 1]) / 2)
                    interface_z.append(interface_depth)
                    break
    
    if not interface_x:
        raise ValueError("No velocity threshold crossing was found in the selected range")
    # Calculate slopes from detected samples before extending either boundary.
    left_slope = right_slope = 0.0
    if len(interface_x) >= 2:
        left_slope = (interface_z[1] - interface_z[0]) / (interface_x[1] - interface_x[0])
        right_slope = (interface_z[-1] - interface_z[-2]) / (interface_x[-1] - interface_x[-2])
    if interface_x[0] > x_min + interval:
        left_z = interface_z[0] + left_slope * (x_min - interface_x[0])
        interface_x.insert(0, x_min)
        interface_z.insert(0, left_z)
    if interface_x[-1] < x_max - interval:
        right_z = interface_z[-1] + right_slope * (x_max - interface_x[-1])
        interface_x.append(x_max)
        interface_z.append(right_z)

    # Create a dense interpolation grid for smoothing
    x_dense = np.linspace(x_min, x_max, 500)  # 500 points for smooth curve
    
    # Apply cubic interpolation for smoother interface
    if len(interface_x) == 1:
        z_dense = np.full_like(x_dense, interface_z[0])
    elif len(interface_x) > 3:
        try:
            interp_func = interp1d(interface_x, interface_z, kind='cubic', 
                                   bounds_error=False, fill_value="extrapolate")
            z_dense = interp_func(x_dense)
            
            # Apply additional smoothing
            from scipy.signal import savgol_filter
            z_dense = savgol_filter(z_dense, window_length=31, polyorder=3)
        except Exception:
            # Fall back to linear interpolation if cubic fails
            interp_func = interp1d(interface_x, interface_z, kind='linear',
                                    bounds_error=False, fill_value="extrapolate")
            z_dense = interp_func(x_dense)
    else:
        # Not enough points for cubic interpolation
        interp_func = interp1d(interface_x, interface_z, kind='linear',
                               bounds_error=False, fill_value="extrapolate")
        z_dense = interp_func(x_dense)

    return x_dense, z_dense, {'raw_x': interface_x, 'raw_z': interface_z,
                              'min_x': x_min, 'max_x': x_max}



# ---------------------------------------------------------------------------
# add velocity interface
# ---------------------------------------------------------------------------
def add_velocity_interface(
    ertData: Any,
    smooth_x: Any,
    smooth_z: Any,
    paraBoundary: Any = 2,
    boundary: Any = 1,
    paraDepth: Any = 30.0,
    paraDX: Any = None,
    paraMaxCellSize: Any = 30,
) -> Any:
    """
    Add a velocity interface line to the geometry and create a mesh with different markers:
    - Outside survey area: marker = 1
    - Inside survey area, above velocity line: marker = 2
    - Inside survey area, below velocity line: marker = 3
    
    Args:
        ertData: ERT data with sensor positions
        smooth_x, smooth_z: Arrays with x and z coordinates of the velocity interface
        paraBoundary: Parameter boundary size (default: 2)
        boundary: Boundary marker (default: 1)
        paraDepth: Depth of parameter domain (default: 30.0)
        paraDX: Horizontal mesh refinement (default: None)
        paraMaxCellSize: Maximum cell size in parameter domain (default: 30)
        
    Returns:
        markers: Array with cell markers
        meshafter: The created mesh with updated markers
    """
    # Create the initial parameter mesh
    mesh_kwargs = {
        'quality': 32,
        'paraMaxCellSize': paraMaxCellSize,
        'paraBoundary': paraBoundary,
        'paraDepth': paraDepth,
        'boundaryMaxCellSize': 500
    }
    if paraDX is not None:
        mesh_kwargs['paraDX'] = paraDX
    
    geo = mt.createParaMeshPLC(ertData, **mesh_kwargs)
    
    # Stack x and z coordinates for the interface
    interface_points = np.vstack((smooth_x, smooth_z)).T
    
    # Extend the interface line beyond the data range by paraBoundary
    input_points = np.vstack((
        np.array([[interface_points[0][0] - paraBoundary, interface_points[0][1]]]),
        interface_points,
        np.array([[interface_points[-1][0] + paraBoundary, interface_points[-1][1]]])
    ))
    
    # Create a polygon line for the interface
    interface_line = mt.createPolygon(input_points.tolist(), isClosed=False,
                                     interpolate='linear', marker=99)
    
    # Add the interface to the geometry
    geo_with_interface = geo + interface_line
    
    # Create a mesh from the combined geometry
    meshafter = mt.createMesh(geo_with_interface, quality=28)
    
    # Initialize all markers to 1 (outside region)
    markers = np.ones(meshafter.cellCount())
    
    # Identify the survey area
    survey_left = ertData.sensors()[0][0] - paraBoundary
    survey_right = ertData.sensors()[-1][0] + paraBoundary
    
    # Process each cell
    for i in range(meshafter.cellCount()):
        cell_x = meshafter.cell(i).center().x()
        cell_y = meshafter.cell(i).center().y()
        
        # Only modify markers within the survey area
        if cell_x >= survey_left and cell_x <= survey_right:
            # Interpolate the interface height at this x position
            interface_y = np.interp(cell_x, input_points[:, 0], input_points[:, 1])
            
            # Set marker based on position relative to interface. Compare
            # elevations, not their magnitudes: magnitudes agree with the
            # elevation order only while both are negative, and would swap the
            # layers for a survey at a real (positive) elevation.
            if cell_y > interface_y:
                markers[i] = 2  # Above interface
            else:
                markers[i] = 3  # Below interface
    
    # Keep original markers for outside cells
    markers[meshafter.cellMarkers()==1] = 1
    
    # Set the updated markers
    meshafter.setCellMarkers(markers)
    
    return markers, meshafter


# ---------------------------------------------------------------------------
# fill holes 2d
# ---------------------------------------------------------------------------
def fill_holes_2d(
    pos: Any,
    cov: Any,
    grid_resolution: Any = 100,
) -> Any:
    """
    Fill holes (0 values) surrounded by 1 values in 2D scattered data.
    
    Parameters:
    -----------
    pos : ndarray of shape (n, 3)
        Position array where first two columns are x,y coordinates
    cov : ndarray of shape (n,)
        Coverage values at each point (0 or 1)
    grid_resolution : int
        Resolution of the grid for interpolation
        
    Returns:
    --------
    filled_cov : ndarray of shape (n,)
        Updated coverage values with holes filled
    """
    # Extract only the first two columns (x, y) from pos
    pos_2d = pos[:, :2]
    
    # Extract min and max coordinates for grid boundaries
    min_coords = np.min(pos_2d, axis=0)
    max_coords = np.max(pos_2d, axis=0)
    
    # Create a regular 2D grid
    x = np.linspace(min_coords[0], max_coords[0], grid_resolution)
    y = np.linspace(min_coords[1], max_coords[1], grid_resolution)
    X, Y = np.meshgrid(x, y)
    
    # Interpolate scattered data to regular grid
    grid_points = np.vstack([X.ravel(), Y.ravel()]).T
    grid_cov = griddata(pos_2d, cov, grid_points, method='nearest').reshape(X.shape)
    
    # Convert to binary
    binary_grid = (grid_cov > 0.5)
    
    # Fill holes using binary_fill_holes from scipy
    filled_grid = ndimage.binary_fill_holes(binary_grid)
    
    # Convert back to original data type
    filled_grid = filled_grid.astype(float)
    
    # Interpolate back to original scattered points
    filled_cov = griddata(grid_points, filled_grid.ravel(), pos_2d, method='nearest')
    
    return filled_cov

# ---------------------------------------------------------------------------
# create Triangles
# ---------------------------------------------------------------------------
def createTriangles(
    mesh: Any,
) -> Any:
    """Generate triangle objects for later drawing.

    Creates triangle for each 2D triangle cell or 3D boundary.
    Quads will be split into two triangles. Result will be cached into mesh._triData.

    Parameters
    ----------
    mesh : :gimliapi:`GIMLI::Mesh`
        2D mesh or 3D mesh

    Returns
    -------
    x : numpy array
        x position of nodes
    y : numpy array
        x position of nodes
    triangles : numpy array Cx3
        cell indices for each triangle, quad or boundary face
    z : numpy array
        z position for given indices
    dataIdx : list of int
        List of indices for a data array
    """
    if hasattr(mesh, '_triData'):
        if hash(mesh) == mesh._triData[0]:
            return mesh._triData[1:]

    x = pg.x(mesh)
    y = pg.y(mesh)
    z = pg.z(mesh)
    #    x.round(1e-1)
    #    y.round(1e-1)

    if mesh.dim() == 2:
        ents = mesh.cells()
    else:
        ents = mesh.boundaries(mesh.boundaryMarkers() != 0)
        if len(ents) == 0:
            for b in mesh.boundaries():
                if b.leftCell() is None or b.rightCell() is None:
                    ents.append(b)

    triangles = []
    dataIdx = []

    for c in ents:
        triangles.append([c.node(0).id(), c.node(1).id(), c.node(2).id()])
        dataIdx.append(c.id())

        if c.shape().nodeCount() == 4:
            triangles.append([c.node(0).id(), c.node(2).id(), c.node(3).id()])
            dataIdx.append(c.id())

    mesh._triData = [hash(mesh), x, y, triangles, z, dataIdx]

    return x, y, triangles, z, dataIdx


# ---------------------------------------------------------------------------
# Mesh Creator
# ---------------------------------------------------------------------------
class MeshCreator:
    """Class for creating and managing meshes for geophysical inversion."""
    
    def __init__(self, quality: float = 28, area: float = 40):
        """
        Initialize MeshCreator with quality and area parameters.
        
        Args:
            quality: Mesh quality parameter (higher is better)
            area: Maximum cell area
        """
        self.quality = quality
        self.area = area
    
    def create_from_layers(self, surface: np.ndarray, 
                          layers: List[np.ndarray],
                          bottom_depth: Optional[float] = None,
                          markers: List[int] = None, *,
                          bottom_elevation: Optional[float] = None,
                          region_areas: Sequence[float] = (0.1, 1.0, 2.0),
                          ) -> Tuple[pg.Mesh, pg.Mesh]:
        """
        Create a mesh from surface and layer boundaries.

        Args:
            surface: Surface coordinates [[x,z],...]
            layers: Exactly two arrays of layer-boundary coordinates, in the
                same (x, elevation) coordinate system as surface.
            bottom_depth: Legacy alias for bottom_elevation; retains elevation semantics.
            bottom_elevation: Absolute bottom elevation, default 30.0. Supply only
                one of bottom_depth and bottom_elevation.
            markers: Three integer region markers, top to bottom (default [2, 3, 2]).
            region_areas: Maximum cell area of each region, top to bottom.

        Returns:
            Tuple of (PyGIMLi mesh, geometry).
        """
        if len(layers) < 1:
            raise ValueError("At least one layer boundary is required")
            
        # The builder reads inputs without changing their elevation datum.
        if len(layers) == 2:
            mesh, centers, markers_array,geom = create_mesh_from_layers(
                surface, layers[0], layers[1],
                bottom_depth, self.quality, self.area,
                bottom_elevation=bottom_elevation, markers=markers,
                region_areas=region_areas,
            )
            return mesh,geom
        else:
            raise NotImplementedError("Currently exactly two layer boundaries are supported")
    
    def create_from_ert_data(self, data, max_depth: float = 30.0, quality: float = 34):
        """
        Create a mesh suitable for ERT inversion from ERT data.
        
        Args:
            data: PyGIMLI ERT data object
            max_depth: Positive parameter-domain depth forwarded as paraDepth.
            quality: Mesh quality parameter
            
        Returns:
            PyGIMLI mesh for ERT inversion
        """
        from pygimli.physics import ert
        if not np.isfinite(max_depth) or max_depth <= 0:
            raise ValueError("max_depth must be finite and positive")
        ert_manager = ert.ERTManager(data)
        return ert_manager.createMesh(data=data, quality=quality, paraDepth=max_depth)
