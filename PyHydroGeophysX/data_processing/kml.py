"""Survey lines and points from Google Earth KML and KMZ files.

KML coordinates are WGS84 longitude and latitude (OGC KML 2.2), so everything
here is in EPSG:4326. Only what places a survey is read: placemark points,
their names and ``ExtendedData`` fields, and line strings.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

#: Placemark fields that give a point's distance along its line, compared
#: without case, spaces or punctuation. A bare ``x`` is left out: it can be an
#: easting.
DISTANCE_FIELDS = ('distance', 'distancem', 'dist', 'distm', 'chainage', 'chainagem',
                   'xm', 'alongm', 'offsetm', 'stationm')


def _local(tag: str) -> str:
    return tag.rsplit('}', 1)[-1]


def _children(element, name: str):
    return [child for child in element.iter() if _local(child.tag) == name]


def _document(path: Path) -> ET.Element:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith('.kml')]
            if not names:
                raise ValueError(f'{path.name} holds no KML document.')
            # doc.kml by convention, else the KML nearest the top of the archive.
            name = next((n for n in names if n.lower() == 'doc.kml'),
                        min(names, key=lambda n: (n.count('/'), n)))
            data = archive.read(name)
    else:
        data = path.read_bytes()
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f'{path.name} is not a readable KML file: {exc}') from None


def _lonlat(element) -> np.ndarray:
    """The ``lon,lat[,alt]`` tuples of a ``coordinates`` element, as (n, 2)."""
    rows = []
    for item in (element.text or '').split():
        parts = item.split(',')
        try:
            rows.append([float(parts[0]), float(parts[1])])
        except (IndexError, ValueError):
            raise ValueError(f'Unreadable KML coordinate {item!r}.') from None
    return np.asarray(rows, dtype=float).reshape(-1, 2)


def read_kml(path) -> Dict[str, List[Dict[str, Any]]]:
    """The points and lines of a KML or KMZ file, in document order.

    Returns ``{'points': [...], 'lines': [...]}``. A point is
    ``{'name', 'lonlat': (lon, lat), 'data': {field: text}}``, its data from
    the placemark's ``ExtendedData``; a line is ``{'name', 'lonlat': (n, 2)}``.
    A ``MultiGeometry`` gives each of its points and lines.
    """
    path = Path(path)
    points, lines = [], []
    for placemark in _children(_document(path), 'Placemark'):
        name = next((child.text or '' for child in placemark if _local(child.tag) == 'name'), '')
        data = {}
        for field in _children(placemark, 'Data'):
            value = next((v.text for v in field if _local(v.tag) == 'value'), None)
            data[field.get('name', '')] = (value or '').strip()
        for field in _children(placemark, 'SimpleData'):
            data[field.get('name', '')] = (field.text or '').strip()
        for geometry in placemark.iter():
            kind = _local(geometry.tag)
            if kind not in ('Point', 'LineString'):
                continue
            coordinates = next(iter(_children(geometry, 'coordinates')), None)
            lonlat = _lonlat(coordinates) if coordinates is not None else np.empty((0, 2))
            if kind == 'Point' and len(lonlat):
                points.append({'name': name.strip(), 'lonlat': lonlat[0], 'data': data})
            elif kind == 'LineString' and len(lonlat) >= 2:
                lines.append({'name': name.strip(), 'lonlat': lonlat})
    if not points and not lines:
        raise ValueError(f'{path.name} has no placemark points or lines.')
    for item in points + lines:
        lonlat = np.atleast_2d(item['lonlat'])
        if (not np.isfinite(lonlat).all() or np.any(np.abs(lonlat[:, 0]) > 180)
                or np.any(np.abs(lonlat[:, 1]) > 90)):
            raise ValueError(f'{path.name}: "{item["name"]}" is not longitude/latitude.')
    return {'points': points, 'lines': lines}


def along_line(lonlat) -> np.ndarray:
    """Distance in metres along ``(n, 2)`` longitudes and latitudes, 0 at the first."""
    lonlat = np.asarray(lonlat, dtype=float)
    lon, lat = lonlat[:, 0], lonlat[:, 1]
    try:
        from pyproj import Geod
        _, _, step = Geod(ellps='WGS84').inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
    except ImportError:
        # Haversine on the mean Earth radius: within 0.5 % of the ellipsoid.
        lon, lat = np.deg2rad(lon), np.deg2rad(lat)
        half = (np.sin(np.diff(lat) / 2) ** 2
                + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2)
        step = 2 * 6371008.8 * np.arcsin(np.sqrt(half))
    return np.r_[0.0, np.cumsum(step)]


def _distance_field(points) -> str:
    """The data field every point gives a distance in, or ''."""
    if len(points) < 2:
        return ''
    for field in points[0]['data']:
        if re.sub(r'[^a-z0-9]', '', field.lower()) not in DISTANCE_FIELDS:
            continue
        try:
            [float(point['data'][field]) for point in points]
        except (KeyError, ValueError):
            continue
        return field
    return ''


def kml_profile(path) -> Tuple[np.ndarray, str]:
    """Control points ``(distance, lon, lat)`` for a survey line, and how they were found.

    Points that carry a distance field (``distance``, ``x_m``, ``chainage``...)
    are placed at that distance. Otherwise the file's one line, or its points
    in document order, are measured along the ground from distance 0 at the
    first. More than one line with no distances is refused: which is the
    survey's is not for this function to guess.
    """
    content = read_kml(path)
    points, lines = content['points'], content['lines']
    field = _distance_field(points)
    if field:
        controls = np.array([[float(p['data'][field]), *p['lonlat']] for p in points])
        controls = controls[np.argsort(controls[:, 0], kind='stable')]
        if np.any(np.diff(controls[:, 0]) <= 0):
            raise ValueError(f'{Path(path).name}: two placemarks share a {field} distance.')
        return controls, f'{len(points)} placemarks at their {field} distance'
    if len(lines) > 1:
        names = ', '.join(f'"{line["name"]}"' for line in lines)
        raise ValueError(f'{Path(path).name} holds {len(lines)} lines ({names}) and no distances: '
                         'save the line of this survey on its own.')
    if lines:
        lonlat, how = lines[0]['lonlat'], f'line "{lines[0]["name"]}"'
    elif len(points) >= 2:
        lonlat, how = np.array([p['lonlat'] for p in points]), f'{len(points)} placemarks in order'
    else:
        raise ValueError(f'{Path(path).name} needs a line or at least two points to place a profile.')
    distance = along_line(lonlat)
    keep = np.r_[True, np.diff(distance) > 0]       # repeated vertices
    return (np.column_stack([distance[keep], lonlat[keep]]),
            f'{how}, distance 0 at its first point')


def kml_positions(path) -> np.ndarray:
    """``(n, 2)`` longitude and latitude of the file's points in document order.

    The positions of a station survey, one per station; a file with no points
    gives its one line's vertices.
    """
    content = read_kml(path)
    if content['points']:
        return np.array([p['lonlat'] for p in content['points']])
    if len(content['lines']) == 1:
        return content['lines'][0]['lonlat']
    raise ValueError(f'{Path(path).name} has no points, and more than one line.')


__all__ = ['DISTANCE_FIELDS', 'along_line', 'kml_positions', 'kml_profile', 'read_kml']
