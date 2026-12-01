"""
Utilidades geométricas compartidas para cálculos con bounding boxes.

Este módulo centraliza funciones geométricas comunes usadas por múltiples analizadores
para evitar duplicación de código.
"""

def calculate_overlap_ratio(box_a, box_b):
    """
    Calcula el overlap ratio entre dos bounding boxes.

    Args:
        box_a: [x1, y1, x2, y2] - Primera bounding box
        box_b: [x1, y1, x2, y2] - Segunda bounding box

    Returns:
        float: Ratio de intersección (área_intersección / área_box_a)
               Valor entre 0.0 (sin overlap) y 1.0 (box_a completamente dentro de box_b)

    Examples:
        >>> box_a = [10, 10, 20, 20]  # Area = 100
        >>> box_b = [15, 15, 25, 25]  # Intersección = 25
        >>> calculate_overlap_ratio(box_a, box_b)
        0.25
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Calcular intersección
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    # Ancho y alto de intersección (0 si no hay overlap)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)

    # Área de intersección
    inter = iw * ih

    # Área de box_a (evitar división por cero)
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))

    return inter / area_a

def calculate_iou(box_a, box_b):
    """
    Calcula el IoU (Intersection over Union) entre dos bounding boxes.

    Args:
        box_a: [x1, y1, x2, y2] - Primera bounding box
        box_b: [x1, y1, x2, y2] - Segunda bounding box

    Returns:
        float: IoU value entre 0.0 (sin overlap) y 1.0 (boxes idénticas)

    Examples:
        >>> box_a = [0, 0, 10, 10]   # Area = 100
        >>> box_b = [5, 5, 15, 15]   # Area = 100, Intersección = 25
        >>> calculate_iou(box_a, box_b)
        0.14285714285714285  # 25 / (100 + 100 - 25)
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Calcular intersección
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    # Ancho y alto de intersección
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih

    # Áreas de ambas boxes
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))

    union = area_a + area_b - inter
    return inter / max(union, 1e-6)

def calculate_box_center(box):
    """
    Calcula el centro de una bounding box.

    Args:
        box: [x1, y1, x2, y2] - Bounding box

    Returns:
        tuple: (center_x, center_y) como floats
    """
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)

def calculate_box_center_int(box):
    """
    Calcula el centro de una bounding box y retorna coordenadas enteras.

    Args:
        box: [x1, y1, x2, y2] - Bounding box

    Returns:
        tuple: (center_x, center_y) como ints redondeados
    """
    x1, y1, x2, y2 = map(float, box)
    return (int(round((x1 + x2) * 0.5)), int(round((y1 + y2) * 0.5)))

def calculate_distance(point_a, point_b):
    """
    Calcula la distancia euclidiana entre dos puntos.

    Args:
        point_a: (x, y) - Primer punto
        point_b: (x, y) - Segundo punto

    Returns:
        float: Distancia euclidiana
    """
    return ((point_a[0] - point_b[0])**2 + (point_a[1] - point_b[1])**2)**0.5

def calculate_box_area(box):
    """
    Calcula el área de una bounding box.

    Args:
        box: [x1, y1, x2, y2] - Bounding box

    Returns:
        float: Área de la box
    """
    return max(0.0, (box[2] - box[0]) * (box[3] - box[1]))

def point_in_box(point, box):
    """
    Verifica si un punto está dentro de una bounding box.

    Args:
        point: (x, y) - Punto a verificar
        box: [x1, y1, x2, y2] - Bounding box

    Returns:
        bool: True si el punto está dentro de la box
    """
    px, py = point
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2
