import numpy as np

# --- Definitions of Standard Bilinear Basis Functions and Their Gradients ---
# These functions define the shape of the interpolation within a single unit element [0,1]x[0,1].
# The local node ordering assumed here is:
# Local Node 0: (0,0) - bottom-left
# Local Node 1: (1,0) - bottom-right
# Local Node 2: (1,1) - top-right
# Local Node 3: (0,1) - top-left

def L1(r, s): # Basis function for local node (0,0) - bottom-left
    return (1.0 - r) * (1.0 - s)

def L2(r, s): # Basis function for local node (1,0) - bottom-right
    return r * (1.0 - s)

def L3_orig(r, s): # Original L3 for (0,1) - top-left
    return (1.0 - r) * s

def L4_orig(r, s): # Original L4 for (1,1) - top-right
    return r * s

def dL1(r, s): # Gradient of L1 w.r.t. (r, s)
    return np.array([-(1.0 - s), -(1.0 - r)])

def dL2(r, s): # Gradient of L2 w.r.t. (r, s)
    return np.array([(1.0 - s), -r])

def dL3_orig(r, s): # Gradient of L3_orig w.r.t. (r, s)
    return np.array([-s, (1.0 - r)])

def dL4_orig(r, s): # Gradient of L4_orig w.r.t. (r, s)
    return np.array([s, r])

# A list of the basis functions and their gradients, ordered by the NEW local node index
# New order: (0,0), (1,0), (1,1), (0,1)
BASIS_FUNCTIONS = [L1, L2, L4_orig, L3_orig]
GRADIENT_FUNCTIONS = [dL1, dL2, dL4_orig, dL3_orig]


def _find_element_and_local_coords(x_q, y_q, coord_x, coord_y):
    """
    Helper function to locate the element containing the query point (x_q, y_q)
    and map (x_q, y_q) to the local (r, s) coordinates within that element.

    Args:
        x_q (float): The x-coordinate of the query point.
        y_q (float): The y-coordinate of the query point.
        coord_x (np.ndarray): 1D array of x-coordinates of the mesh nodes.
                              Assumed to be sorted and evenly spaced.
        coord_y (np.ndarray): 1D array of y-coordinates of the mesh nodes.
                              Assumed to be sorted and evenly spaced.

    Returns:
        tuple: (r, s, i_x_elem, i_y_elem) if the point is within the domain,
               where (r, s) are local coordinates [0,1] within the element,
               and (i_x_elem, i_y_elem) are the (x-index, y-index)
               of the bottom-left node of the containing element in coord_x/coord_y.
        tuple: (np.nan, np.nan, np.nan, np.nan) if the point is outside the domain.
    """
    nx = len(coord_x)
    ny = len(coord_y)

    # 1. Check if the query point is within the overall mesh bounds
    # Small tolerance to handle floating point inaccuracies at boundaries
    tolerance = 1e-9
    if not (coord_x[0] - tolerance <= x_q <= coord_x[-1] + tolerance and
            coord_y[0] - tolerance <= y_q <= coord_y[-1] + tolerance):
        return np.nan, np.nan, np.nan, np.nan

    # Calculate grid spacing
    dx = coord_x[1] - coord_x[0]
    dy = coord_y[1] - coord_y[0]

    # Determine the (x-index, y-index) of the bottom-left node of the containing element
    # Use max/min to handle edge cases where x_q or y_q are exactly at the right/top boundary
    # This ensures it correctly maps to the last available element.
    i_x_elem = min(int((x_q - coord_x[0]) / dx), nx - 2)
    i_y_elem = min(int((y_q - coord_y[0]) / dy), ny - 2)

    # Handle points exactly on the rightmost/topmost boundary
    if x_q >= coord_x[-1] - tolerance and nx > 1:
        i_x_elem = nx - 2
    if y_q >= coord_y[-1] - tolerance and ny > 1:
        i_y_elem = ny - 2

    # Get the physical coordinates of the bottom-left corner of the identified element
    x0_elem = coord_x[i_x_elem]
    y0_elem = coord_y[i_y_elem]

    # 2. Map physical query point to local (r, s) coordinates within [0, 1]
    # r = (x_q - x_min_of_element) / (width_of_element)
    r = (x_q - x0_elem) / dx
    s = (y_q - y0_elem) / dy

    # Clamp r,s to [0,1] to handle tiny floating point errors on boundaries
    r = np.clip(r, 0.0, 1.0)
    s = np.clip(s, 0.0, 1.0)

    return r, s, i_x_elem, i_y_elem

def query_solution(x_q, y_q, coord_x, coord_y, solution_matrix):
    """
    Interpolates the scalar solution value at a given query point (x_q, y_q)
    using bilinear interpolation on a structured quadrilateral mesh.

    Args:
        x_q (float): The x-coordinate of the query point.
        y_q (float): The y-coordinate of the query point.
        coord_x (np.ndarray): 1D array of x-coordinates of the mesh nodes.
        coord_y (np.ndarray): 1D array of y-coordinates of the mesh nodes.
        solution_matrix (np.ndarray): 2D array (ny x nx) containing the
                                       solution values at each mesh node.

    Returns:
        float: The interpolated solution value at (x_q, y_q).
        np.nan: If the query point is outside the domain.
    """
    r, s, i_x_elem, i_y_elem = _find_element_and_local_coords(x_q, y_q, coord_x, coord_y)

    if np.isnan(r): # Point is outside the domain
        return np.nan

    # Retrieve the solution values at the four nodes of the identified element
    # Order for u_nodes MUST match the BASIS_FUNCTIONS list:
    # (0,0), (1,0), (1,1), (0,1)
    u_nodes = [
        solution_matrix[i_y_elem][i_x_elem],       # Local node 0: (x_elem, y_elem)
        solution_matrix[i_y_elem][i_x_elem + 1],   # Local node 1: (x_elem+1, y_elem)
        solution_matrix[i_y_elem + 1][i_x_elem + 1], # Local node 2: (x_elem+1, y_elem+1) - THIS WAS CHANGED
        solution_matrix[i_y_elem + 1][i_x_elem]    # Local node 3: (x_elem, y_elem+1)   - THIS WAS CHANGED
    ]

    # Perform interpolation using the basis functions evaluated at (r, s)
    interpolated_value = 0.0
    for i in range(4):
        interpolated_value += BASIS_FUNCTIONS[i](r, s) * u_nodes[i]

    return interpolated_value

def query_solution_derivative(x_q, y_q, coord_x, coord_y, solution_matrix):
    """
    Calculates the gradient (derivative vector) of the solution at a given
    query point (x_q, y_q) using bilinear interpolation.
    The gradient is returned in physical (x,y) coordinates.

    Args:
        x_q (float): The x-coordinate of the query point.
        y_q (float): The y-coordinate of the query point.
        coord_x (np.ndarray): 1D array of x-coordinates of the mesh nodes.
        coord_y (np.ndarray): 1D array of y-coordinates of the mesh nodes.
        solution_matrix (np.ndarray): 2D array (ny x nx) containing the
                                       solution values at each mesh node.

    Returns:
        np.ndarray: A 2D array [du/dx, du/dy] representing the gradient at (x_q, y_q).
        np.array([np.nan, np.nan]): If the query point is outside the domain.
    """
    r, s, i_x_elem, i_y_elem = _find_element_and_local_coords(x_q, y_q, coord_x, coord_y)

    if np.isnan(r): # Point is outside the domain
        return np.array([np.nan, np.nan])

    # Retrieve the solution values at the four nodes of the identified element
    # Order for u_nodes MUST match the GRADIENT_FUNCTIONS list:
    # (0,0), (1,0), (1,1), (0,1)
    u_nodes = [
        solution_matrix[i_y_elem][i_x_elem],
        solution_matrix[i_y_elem][i_x_elem + 1],
        solution_matrix[i_y_elem + 1][i_x_elem + 1], # Local node 2: (x_elem+1, y_elem+1) - THIS WAS CHANGED
        solution_matrix[i_y_elem + 1][i_x_elem]    # Local node 3: (x_elem, y_elem+1)   - THIS WAS CHANGED
    ]

    # Calculate the gradient in local (r, s) coordinates
    # Sum of (dL_i(r,s) * u_i)
    d_local_u = np.zeros(2) # [du/dr, du/ds]
    for i in range(4):
        d_local_u += GRADIENT_FUNCTIONS[i](r, s) * u_nodes[i]

    # Calculate the inverse of the Jacobian matrix (J_inv)
    # J = [[dx/dr, dx/ds], [dy/dr, dy/ds]]
    # For structured grid elements, dx/dr = element_width, dy/ds = element_height, others 0
    # So, J = [[dx, 0], [0, dy]]
    dx = coord_x[1] - coord_x[0]
    dy = coord_y[1] - coord_y[0]

    # J_inv = [[1/dx, 0], [0, 1/dy]]
    # This is true for axis-aligned rectangular elements.
    J_inv = np.array([[1/dx, 0], [0, 1/dy]])

    # Transform the local gradient to physical gradient: [du/dx, du/dy] = J_inv @ [du/dr, du/ds]
    d_physical_u = J_inv @ d_local_u

    return d_physical_u
