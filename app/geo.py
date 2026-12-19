import numpy as np
from math import radians, sin, cos, asin, sqrt

def haversine(lat1, lon1, lat2, lon2):
    r = 6371
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * r * asin(sqrt(a))

def haversine_matrix(ship_lat, ship_lon, dis_lat, dis_lon):
    r = 6371
    lat1 = np.radians(ship_lat)[:, None]
    lon1 = np.radians(ship_lon)[:, None]
    lat2 = np.radians(dis_lat)[None, :]
    lon2 = np.radians(dis_lon)[None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))