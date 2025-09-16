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


def _find_element_and_local_coords_single_point(x_q_single, y_q_single, coord_x, coord_y):
    """
    Helper function to locate the element containing a SINGLE query point (x_q_single, y_q_single)
    and map (x_q_single, y_q_single) to the local (r, s) coordinates within that element.

    Args:
        x_q_single (float): The x-coordinate of the query point.
        y_q_single (float): The y-coordinate of the query point.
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
    if not (coord_x[0] - tolerance <= x_q_single <= coord_x[-1] + tolerance and
            coord_y[0] - tolerance <= y_q_single <= coord_y[-1] + tolerance):
        return np.nan, np.nan, np.nan, np.nan

    # Calculate grid spacing
    dx = coord_x[1] - coord_x[0]
    dy = coord_y[1] - coord_y[0]

    # Determine the (x-index, y-index) of the bottom-left node of the containing element
    # Use max/min to handle edge cases where x_q_single or y_q_single are exactly at the right/top boundary
    # This ensures it correctly maps to the last available element.
    i_x_elem = min(int((x_q_single - coord_x[0]) / dx), nx - 2)
    i_y_elem = min(int((y_q_single - coord_y[0]) / dy), ny - 2)

    # Handle points exactly on the rightmost/topmost boundary
    if x_q_single >= coord_x[-1] - tolerance and nx > 1:
        i_x_elem = nx - 2
    if y_q_single >= coord_y[-1] - tolerance and ny > 1:
        i_y_elem = ny - 2


    # Get the physical coordinates of the bottom-left corner of the identified element
    x0_elem = coord_x[i_x_elem]
    y0_elem = coord_y[i_y_elem]

    # 2. Map physical query point to local (r, s) coordinates within [0, 1]
    # r = (x_q_single - x_min_of_element) / (width_of_element)
    r = (x_q_single - x0_elem) / dx
    s = (y_q_single - y0_elem) / dy

    # Clamp r,s to [0,1] to handle tiny floating point errors on boundaries
    r = np.clip(r, 0.0, 1.0)
    s = np.clip(s, 0.0, 1.0)

    return r, s, i_x_elem, i_y_elem


def query_solution(x_q, y_q, coord_x, coord_y, potential_matrix):
    """
    Interpolates the scalar solution value at given query points (x_q, y_q)
    using bilinear interpolation on a structured quadrilateral mesh.

    Args:
        x_q (np.ndarray): 1D array of x-coordinates of the query points.
        y_q (np.ndarray): 1D array of y-coordinates of the query points.
        coord_x (np.ndarray): 1D array of x-coordinates of the mesh nodes.
        coord_y (np.ndarray): 1D array of y-coordinates of the mesh nodes.
        potential_matrix (np.ndarray): 2D array (ny x nx) containing the
                                       solution values at each mesh node.

    Returns:
        np.ndarray: A 1D array of interpolated solution values, same shape as x_q.
                    Returns np.nan for points outside the domain.
    """
    if not (isinstance(x_q, np.ndarray) and isinstance(y_q, np.ndarray) and
            x_q.shape == y_q.shape):
        raise ValueError("x_q and y_q must be NumPy arrays of the same shape.")

    num_queries = x_q.shape[0]
    results = np.full(num_queries, np.nan) # Initialize results with NaN

    for idx in range(num_queries):
        r, s, i_x_elem, i_y_elem = _find_element_and_local_coords_single_point(
            x_q[idx], y_q[idx], coord_x, coord_y
        )

        if np.isnan(r): # Point is outside the domain
            results[idx] = np.nan
            continue

        # Retrieve the solution values at the four nodes of the identified element
        # Order for u_nodes MUST match the BASIS_FUNCTIONS list:
        # (0,0), (1,0), (1,1), (0,1)
        u_nodes = [
            potential_matrix[i_y_elem][i_x_elem],       # Local node 0: (x_elem, y_elem)
            potential_matrix[i_y_elem][i_x_elem + 1],   # Local node 1: (x_elem+1, y_elem)
            potential_matrix[i_y_elem + 1][i_x_elem + 1], # Local node 2: (x_elem+1, y_elem+1)
            potential_matrix[i_y_elem + 1][i_x_elem]    # Local node 3: (x_elem, y_elem+1)
        ]

        # Perform interpolation using the basis functions evaluated at (r, s)
        interpolated_value = 0.0
        for i in range(4):
            interpolated_value += BASIS_FUNCTIONS[i](r, s) * u_nodes[i]
        results[idx] = interpolated_value

    return results

def query_solution_derivative(x_q, y_q, coord_x, coord_y, potential_matrix):
    """
    Calculates the gradient (derivative vector) of the solution at given
    query points (x_q, y_q) using bilinear interpolation.
    The gradient is returned in physical (x,y) coordinates.

    Args:
        x_q (np.ndarray): 1D array of x-coordinates of the query points.
        y_q (np.ndarray): 1D array of y-coordinates of the query points.
        coord_x (np.ndarray): 1D array of x-coordinates of the mesh nodes.
        coord_y (np.ndarray): 1D array of y-coordinates of the mesh nodes.
        potential_matrix (np.ndarray): 2D array (ny x nx) containing the
                                       solution values at each mesh node.

    Returns:
        np.ndarray: A 2D array of gradients, with shape (num_queries, 2).
                    Returns np.array([np.nan, np.nan]) for points outside the domain.
    """
    if not (isinstance(x_q, np.ndarray) and isinstance(y_q, np.ndarray) and
            x_q.shape == y_q.shape):
        raise ValueError("x_q and y_q must be NumPy arrays of the same shape.")

    num_queries = x_q.shape[0]
    results = np.full((num_queries, 2), np.nan) # Initialize results with NaN

    dx = coord_x[1] - coord_x[0]
    dy = coord_y[1] - coord_y[0]
    J_inv = np.array([[1/dx, 0], [0, 1/dy]]) # J_inv is constant for uniform mesh

    for idx in range(num_queries):
        r, s, i_x_elem, i_y_elem = _find_element_and_local_coords_single_point(
            x_q[idx], y_q[idx], coord_x, coord_y
        )

        if np.isnan(r): # Point is outside the domain
            results[idx, :] = np.nan
            continue

        # Retrieve the solution values at the four nodes of the identified element
        u_nodes = [
            potential_matrix[i_y_elem][i_x_elem],
            potential_matrix[i_y_elem][i_x_elem + 1],
            potential_matrix[i_y_elem + 1][i_x_elem + 1], # Local node 2: (x_elem+1, y_elem+1)
            potential_matrix[i_y_elem + 1][i_x_elem]    # Local node 3: (x_elem, y_elem+1)
        ]

        # Calculate the gradient in local (r, s) coordinates
        d_local_u = np.zeros(2) # [du/dr, du/ds]
        for i in range(4):
            d_local_u += GRADIENT_FUNCTIONS[i](r, s) * u_nodes[i]

        # Transform the local gradient to physical gradient: [du/dx, du/dy] = J_inv @ [du/dr, du/ds]
        d_physical_u = J_inv @ d_local_u
        results[idx, :] = d_physical_u

    return results
