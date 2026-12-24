# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added explicit NaN/Inf finiteness validation across primitive constructors.
"""Original metric primitive and surface constructors."""
import math
import numpy as np
from .scene import Mesh


def triangles(vertices, faces):
    points = np.asarray(vertices, dtype='f4')
    indices = np.asarray(faces)
    if points.ndim != 2 or points.shape[1] != 3 or indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError("expected XYZ vertices and triples of zero-based indices")
    if not np.isfinite(points).all():
        raise ValueError("triangle vertices must be finite")
    if indices.dtype == np.bool_ or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= len(points)):
        raise ValueError("face index outside vertex array")
    poly = points[indices]
    normals = np.cross(poly[:,1].astype('f8')-poly[:,0].astype('f8'), poly[:,2].astype('f8')-poly[:,0].astype('f8'))
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-10):
        raise ValueError("degenerate triangle")
    return Mesh(poly.reshape(-1,3), np.repeat((normals / lengths[:,None]).astype('f4'), 3, axis=0))


def prism(profile, depth):
    """Extrude a convex CCW polygon in XZ around the Y origin."""
    if not (math.isfinite(depth) and depth > 0) or len(profile) < 3:
        raise ValueError("prism requires a polygon and positive depth")
    points = [(x, y, z) for y in (-depth/2, depth/2) for x,z in profile]
    n = len(profile)
    faces = []
    for i in range(1,n-1):
        faces.extend([(0,i,i+1),(n,n+i+1,n+i)])
    for i in range(n):
        j = (i+1) % n
        faces.extend([(i,n+i,n+j),(i,n+j,j)])
    return triangles(points, faces)


def box(width=1, depth=1, height=1):
    if not all(math.isfinite(v) and v > 0 for v in (width, depth, height)):
        raise ValueError("box dimensions must be positive")
    x = width/2
    return prism([(-x,0),(x,0),(x,height),(-x,height)],depth)


def lathe(profile, sides=48):
    """Revolve [(radius,z), ...] about Z, with closed ends and flat facets."""
    if isinstance(sides, bool) or not isinstance(sides, int) or sides < 3 or len(profile) < 2 or any(not (math.isfinite(r) and r > 0 and math.isfinite(z)) for r,z in profile):
        raise ValueError("lathe requires positive radii, two rings and at least three sides")
    verts = [(r*math.cos(i*math.tau/sides), r*math.sin(i*math.tau/sides), z)
             for r,z in profile for i in range(sides)]
    faces = []
    for row in range(len(profile)-1):
        for i in range(sides):
            a, b = row*sides+i, row*sides+(i+1)%sides
            faces.extend([(a,b,b+sides),(a,b+sides,a+sides)])
    top = (len(profile)-1)*sides
    for i in range(1,sides-1):
        faces.extend([(0,i+1,i),(top,top+i,top+i+1)])
    return triangles(verts,faces)


def cylinder(radius=0.5, height=1, sides=48):
    if not (math.isfinite(radius) and radius > 0 and math.isfinite(height) and height > 0):
        raise ValueError("height must be positive")
    return lathe([(radius,0),(radius,height)],sides)


def ring(radius, tube, segments=96, sides=10):
    """Smooth torus in the XY plane, centred on the origin."""
    if (isinstance(segments, bool) or isinstance(sides, bool)
            or not isinstance(segments, int) or not isinstance(sides, int)
            or not (math.isfinite(radius) and math.isfinite(tube) and radius > tube > 0)
            or min(segments,sides) < 3):
        raise ValueError("ring requires radius > tube > 0 and at least three subdivisions")
    verts, normals, faces = [], [], []
    for i in range(segments):
        a = math.tau*i/segments
        for j in range(sides):
            b = math.tau*j/sides
            normal = (math.cos(a)*math.cos(b), math.sin(a)*math.cos(b), math.sin(b))
            normals.append(normal)
            verts.append((radius*math.cos(a)+tube*normal[0],radius*math.sin(a)+tube*normal[1],tube*normal[2]))
            k = i*sides+j
            m = ((i+1)%segments)*sides+j
            faces.extend([(k,m,((i+1)%segments)*sides+(j+1)%sides),(k,((i+1)%segments)*sides+(j+1)%sides,i*sides+(j+1)%sides)])
    ids = np.asarray(faces).ravel()
    return Mesh(np.asarray(verts)[ids],np.asarray(normals)[ids])
