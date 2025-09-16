#!/usr/bin/env python
# coding: utf-8

# # Calculate the electric field between two brass plates
# check notability for diagram of geometry
# Extend the domain to have multiple brass blocks

# In[412]:


import matplotlib.pyplot as plt
import numpy as np

num_x = 40
num_y = 20

length_x = 4
length_y = 2

coord_x = np.linspace(-length_x / 2, length_x / 2, num_x)
coord_y = np.linspace(-length_y / 2, length_y / 2, num_y)
mesh_x, mesh_y = np.meshgrid(coord_x, coord_y, indexing='xy')

# This is the margin at each end of the x and y directions, respectively
# Copper is 485.8um, Kapton is 76.2um

L = 0.1 * length_x # The length of the kapton slip
H = 0.6 * length_y
W = 0.2 * length_x  # The width of each brass block

# The distance from the end of the MLFC to the border of the simulation boundary
b = (length_y - H) / 2

# Define the points inside the brass
# mask_brass = (np.abs(mesh_x) >= L/2) & (np.abs(mesh_y) <= H / 2)

# ============== Create the geometry
mask_brass = np.zeros(np.shape(mesh_x), dtype=bool)
# Define the brass blocks
block_id = 0
while block_id*(W/2+L) <= length_x:
    mask_brass |= np.abs(mesh_x + length_x / 2 - block_id*(W/2 + L)) <= L/2
    block_id += 1

# Cut off the top and bottom
mask_brass &= np.abs(mesh_y) <= H/2

# Get the points on the surface of the brass
mask_brass_surface = np.full([num_y, num_x], False)
surface2id = {}  # Need to be able to access the indices, use negative values to indicate surface-ness
id2surface = {}

# Cardinal directions in N, E, S, W
card_directions = np.array([[0, 1], [1, 0], [0, -1], [-1, 0]], int)

surface_id = -1
# For the matrix indexing, we're using rows for y and cols for x so it is reversed
for i in range(num_x):
    for j in range(num_y):
        # Only proceed if the current point is brass
        if mask_brass[j, i]:
            # Check if there's at least one neighbor that's not brass, in which case it's at the surface
            position = np.array([i, j])
            is_surface = False
            for direction in card_directions:
                new_position = position + direction
                # We have to do this check because -1 is valid python indexing
                if -1 in new_position:
                    continue
                try:
                    is_surface = is_surface | (not mask_brass[new_position[1], new_position[0]])
                except IndexError:
                    continue
            
            mask_brass_surface[j, i] = is_surface
            # Negative indexing for the surface elements
            if is_surface:
                surface2id[(j, i)] = surface_id
                surface2id[surface_id] = (j, i)
                surface_id -= 1
mask_brass_interior = mask_brass & (~mask_brass_surface)

# Plot the grid points
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

if num_x < 100:
    scatter_size = 4  # Works for 20x20
elif num_x >= 100:
    scatter_size = 0.5  # Works for 200x200
else:
    scatter_size = 1

axes[0].scatter(mesh_x, mesh_y, s=scatter_size)
axes[0].scatter(mesh_x[mask_brass], mesh_y[mask_brass], s=scatter_size)
axes[0].set_aspect('equal')
axes[0].set_title(f'brass points resolution {num_x}x{num_y}')

axes[1].scatter(mesh_x, mesh_y, s=scatter_size)
axes[1].scatter(mesh_x[mask_brass], mesh_y[mask_brass], s=scatter_size)
axes[1].scatter(mesh_x[mask_brass_interior], mesh_y[mask_brass_interior], s=scatter_size)
axes[1].set_aspect('equal')
axes[1].set_title('interior brass points (green)')

axes[2].scatter(mesh_x, mesh_y, s=scatter_size)
axes[2].scatter(mesh_x[mask_brass], mesh_y[mask_brass], s=scatter_size)
axes[2].scatter(mesh_x[mask_brass_surface], mesh_y[mask_brass_surface], s=scatter_size)
axes[2].set_aspect('equal')
axes[2].set_title('surface points (green)')

plt.show()


# # Define a relation between 2D grid location and linear matrix index
# This is important because we want to exclude nodes within the brass block (since their potential is set to zero)

# In[413]:


tuple2flat = {}
flat2tuple = {}
num_verts = 0
for i in range(num_x):
    for j in range(num_y):
        # Only include the non-brass points
        # if not mask_brass_interior[i, j]:
        if not mask_brass[j, i]:
            tuple2flat[(j, i)] = num_verts
            flat2tuple[num_verts] = (j, i)
            num_verts += 1

print(f'Number of vertices is {num_verts}')
print(f'Should be equal to: {num_x*num_y - np.count_nonzero(mask_brass)=}')

# # Define a relation between elements and the edge nodes

# In[414]:


element2verts = {}
sw_corner2element = {}

surface_element_indices = []

ccw_order = [np.array(direction) for direction in ((0, 0), (1, 0), (1, 1), (0, 1))]

num_elements = 0
for i in range(num_x - 1):
    for j in range(num_y - 1):

        # Skip the elements that are inside the brass interior
        # if mask_brass_interior[(i, j)] or mask_brass_interior[(i+1,j+1)]:
        # if mask_brass[(i, j)] or mask_brass[(i+1,j+1)]:
        if mask_brass[(j, i)] and mask_brass[(j, i+1)] and  mask_brass[(j+1,i+1)] and mask_brass[(j+1, i)]:
            continue

        pos_element = np.array([j, i])

        # Account for the neighbors that are D.B.C nodes, which we give None as a placeholder
        neighbor_verts = []
        for direction in ccw_order:
            try:
                test_dir = pos_element + direction
                neighbor = tuple2flat[test_dir[1], test_dir[0]]
                neighbor_verts.append(neighbor)
            except KeyError:
                # If we're here, then the neighboring vertex is not in the calculation space, but it might still be a surface brass node
                try:
                    neighbor = surface2id[*(pos_element + direction)]
                    neighbor_verts.append(neighbor)
                    # This indicates that we need to integrate over the node when constructing the force vector
                    surface_element_indices.append((j, i))
                except KeyError:
                    # This is a weird case that I'm not sure should happen
                    Warning("Neighbor wasn't found in standard nodes or surface nodes. Double check this case")
                    neighbor_verts.append(None)

        # print(i, j)
        element2verts[num_elements] = neighbor_verts
        sw_corner2element[(j, i)] = num_elements

        num_elements = num_elements + 1

# It's possible to add duplicates of the surface elements, so we get only the unique elements
surface_element_indices = list(set(surface_element_indices))


# In[415]:


mask_elements = np.array(list(sw_corner2element.keys()))

# print(mask_elements)
print(len(mask_elements))

fig = plt.figure(figsize=(10, 10))

h_x = length_x / num_x
h_y = length_y / num_y

plt.scatter(mesh_x, mesh_y, s=scatter_size)
plt.scatter(mesh_x[mask_brass], mesh_y[mask_brass], s=scatter_size)

# for i in range(num_x):
#     for j in range(num_y):
#         try:
#             id_element = tuple2flat[(i, j)]
#             plt.annotate(f'{id_element}', (coord_x[i], coord_y[j]))
#         except KeyError:
#             continue

element_coords = np.zeros([len(mask_elements), 2])

# Save all element locations before plotting, otherwise it's very slow
for k in range(len(mask_elements)):
    i, j = mask_elements[k]
    # We have to swap the x and y indices because we're using matrix ordering
    element_coords[k] = coord_x[j] + h_x / 2, coord_y[i] + h_y / 2

plt.scatter(element_coords[:, 0], element_coords[:, 1], s=2*scatter_size, c='C4', marker='x')
    # plt.annotate(f'{sw_corner2element[(i, j)]}', (coord_x[i] + h_x / 2, coord_y[j] + h_y / 2), size=10)
plt.gca().set_aspect('equal')
plt.title('element points (purple)')
plt.show()


# ## Define the integration for (unit) square elements
# Using linear interpolating polynomials over square elements\
# Notability has the derivation of the polynomials, their derivatives, and their corresponding inner products (integrals over $[0, 1]^2$)

# In[416]:


# This assumes the CCW from bottom left ordering
L1_L1 = 1 / 9
L1_L2 = 1 / 18
L1_L3 = 1 / 36

dL1_dL1 = 2 / 3
dL1_dL2 = -1 / 6
dL1_dL3 = -1 / 3

# 4x4 matrix for the effects of this element on all its neighboring nodes
local_stiff = np.array([[dL1_dL1, dL1_dL2, dL1_dL3, dL1_dL2], [dL1_dL2, dL1_dL1, dL1_dL2, dL1_dL3], [dL1_dL3, dL1_dL2, dL1_dL1, dL1_dL2], [dL1_dL2, dL1_dL3, dL1_dL2, dL1_dL1]])


# # Create a FEA matrix

# In[417]:


stiff_mat = np.zeros([num_verts, num_verts])
# force_vec = np.zeros(num_verts)

hit_matrix = np.zeros([num_x, num_y])

for element in sw_corner2element.values():
    print(element)
    neighbor_verts = element2verts[element]

    # Index into the local stiffness matrix
    for local_start in range(4):
        for local_end in range(4):
            # This was the old way I checked if the neighbor was outside the domain
            if neighbor_verts[local_start] == None or neighbor_verts[local_end] == None:
                continue
            # Now I'm using negative indices to index the DBC
            if neighbor_verts[local_start] < 0 or neighbor_verts[local_end] < 0:
                continue
            local_stiff[local_start, local_end]
            stiff_mat[neighbor_verts[local_start], neighbor_verts[local_end]] += local_stiff[local_start, local_end]

nnz_col = np.count_nonzero(stiff_mat, 0)
nnz_row = np.count_nonzero(stiff_mat, 1)

print(f'Counting cols/rows with {0} nonzero')
print(np.count_nonzero(nnz_col == 0))
print(np.count_nonzero(nnz_row == 0))
print(f'Counting cols/rows with {4} nonzero')
print(np.count_nonzero(nnz_col == 4))
print(np.count_nonzero(nnz_row == 4))
print(f'Counting cols/rows with {6} nonzero')
print(np.count_nonzero(nnz_col == 6))
print(np.count_nonzero(nnz_row == 6))
print(f'Counting cols/rows with {9} nonzero')
print(np.count_nonzero(nnz_col == 9))
print(np.count_nonzero(nnz_row == 9))

plt.spy(stiff_mat)
plt.show()

print(f'Is stiffness matrix symmetric? {np.all(stiff_mat == stiff_mat.transpose())}')


# # Construct the force vector
# Find the DBC by iterating over surface copper nodes and checking for valid interior neighbors

# In[418]:


force_vec = np.zeros(num_verts)

brass_potential = 1  # Setting the potential at the brass to fixed constant

# eight_directions = np.array([[0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1]])

diag_directions = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])

for i in range(num_x):
    for j in range(num_y):
        pos_element = np.array([i, j])

        # # Point charge at center
        # if i == int(num_x / 2) and j == int(num_y / 2):
        #     id_element = tuple2flat[*pos_element]
        #     force_vec[id_element] = 10

        # DBC: Check for valid interior neighbors
        if mask_brass_surface[(i, j)]:
            # print('brass surface')
            for direction in card_directions:
                try:
                    id_neigh = tuple2flat[*(pos_element + direction)]
                    if id_neigh == 1:
                        print(f"subtracting {np.around(L1_L2, 5)} \tfrom {id_neigh}")
                    # We need to add the contribution twice, since the vertices overlap in two elements
                    force_vec[id_neigh] -= brass_potential * L1_L2
                    # print('cardinal neighbor', -brass_potential * dL1_dL2)
                except KeyError:
                    # See if there's a valid node in a different direction
                    continue
            for direction in diag_directions:
                try:
                    id_neigh = tuple2flat[*(pos_element + direction)]
                    if id_neigh == 1:
                        print(f"subtracting {np.around(L1_L3, 5)} \tfrom {id_neigh}")
                    force_vec[id_neigh] -= brass_potential * L1_L3
                    # print('diagonal neighbor', -brass_potential * dL1_dL3)
                except KeyError:
                    # See if there's a valid node in a different direction
                    continue


# In[419]:


# Construct the force vector integrating over elements instead
force_vec = np.zeros(num_verts)
brass_potential = 0  # Setting the potential at the brass to fixed constant

for element_tuple in surface_element_indices:
    # print(element_tuple)

    element = sw_corner2element[element_tuple]
    neighbor_verts = element2verts[element]

    # print(neighbor_verts)

    # Handling the Dirichlet condition by integrating in the force vector
    for i, start_id in enumerate(neighbor_verts):
        for j, end_id in enumerate(neighbor_verts):

            # We want an domain starting node and a brass surface end node
            if end_id >= 0 or start_id < 0:
                continue
            
            # We need to see how far around the ring the vertices are from each other (using CCW from SW corner convention)
            displacement = np.abs(i - j)
            if displacement >= 3:  # This is like saying 270 degrees is the same as 90 for our purposes
                displacement = 1

            # print(f"{start_id=}, {end_id=}\t {i=}, {j=} {displacement=}")

            if displacement == 1:
                force_vec[start_id] -= brass_potential * L1_L2
            if displacement == 2:
                force_vec[start_id] -= brass_potential * L1_L3
            else:
                Warning('The displacement is not 1 or 2. Double check this code')
    
    # break

# Line of charge in the center of the chamber
half_x = int(num_x/2)
low_y = int(0.2 * num_y)
high_y = num_y - low_y
for id_y in range(low_y, high_y):
    force_vec[tuple2flat[id_y, half_x]] = 50
    force_vec[tuple2flat[id_y, half_x - 1]] = 50

np.set_printoptions(threshold=10000, linewidth=400)

# Only print the matrix if it's relatively small
if num_verts < 100:
    for i, row in enumerate(stiff_mat):
        print(row, end='')
        print(f'\t{force_vec[i]}')


# In[420]:


potential = np.linalg.solve(stiff_mat, force_vec)

print('Matrix is all zero: ', np.all(potential == 0))

potential_matrix = np.full([num_x, num_y], np.nan)
charge_density = np.zeros([num_x, num_y])

potential_matrix[mask_brass_surface] = brass_potential
# potential_matrix[mask_brass_surface] = 0

for id_flat in flat2tuple.keys():
    i, j = flat2tuple[id_flat]

    potential_matrix[i, j] = potential[id_flat]
    # potential_matrix[j, i] = potential[id_flat]


print('Matrix extrema: ', np.max(potential_matrix[~np.isnan(potential_matrix)]), np.min(potential_matrix[~np.isnan(potential_matrix)]))

plt.imshow(potential_matrix, interpolation=None, origin='lower')
plt.colorbar()
plt.show()

# half_x = int(0.5 * num_x)

# plt.plot((potential_matrix[half_x, :] + potential_matrix[half_x + 1, :]) / 2)
# plt.show()

# plt.plot(potential_matrix[:, int(num_y / 2)])
# plt.show()


# # Define the interpolating functions
# The plots above are just the values at discrete points; but FEA is based on these functions

# In[421]:


from gemini_interpolator_v2 import query_solution, query_solution_derivative

high_res = 300

high_res_x = np.linspace(coord_x[0], coord_x[-1], high_res)
high_res_y = np.linspace(coord_y[0], coord_y[-1], high_res)


x_q, y_q = np.meshgrid(high_res_x, high_res_y, indexing='xy')


potential_highres = query_solution(x_q.flatten(), y_q.flatten(), coord_x, coord_y, potential_matrix)
potential_highres = potential_highres.reshape([high_res, high_res])

interpolated_gradient_highres = query_solution_derivative(x_q.flatten(), y_q.flatten(), coord_x, coord_y, potential_matrix)
grad_x_highres = interpolated_gradient_highres[:, 0].reshape([high_res, high_res])
grad_y_highres = interpolated_gradient_highres[:, 1].reshape([high_res, high_res])

interpolated_gradient = query_solution_derivative(mesh_x.flatten(), mesh_y.flatten(), coord_x, coord_y, potential_matrix)
grad_x = interpolated_gradient[:, 0].reshape([num_x, num_y])
grad_y = interpolated_gradient[:, 1].reshape([num_x, num_y])


# In[422]:


fig, axes = plt.subplots(1, 3, figsize=(30, 10))

axes[0].imshow(potential_highres, origin='lower')
axes[0].set_title('Electric Potential')
axes[0].set_xlabel('X direction')
axes[0].set_ylabel('Y direction')

if num_x < 100:
    reduce = 1  # Works for 20x20
elif num_x >= 100:
    reduce = 10 # Works for 200x200
else:
    reduce = 2

axes[1].quiver(mesh_x[::-reduce, ::-reduce], mesh_y[::-reduce, ::-reduce], grad_x[::-reduce, ::-reduce], grad_y[::-reduce, ::-reduce], units='xy')
axes[1].set_title('Electric Field')
axes[1].set_xlabel('X direction')
axes[1].set_ylabel('Y direction')

axes[2].streamplot(mesh_x, mesh_y, grad_x, grad_y, density=4, linewidth=None)
axes[2].set_title('Field Lines')
axes[2].set_xlabel('X direction')
axes[2].set_ylabel('Y direction')
plt.show()


# In[423]:


fig, axes = plt.subplots(1, 3, figsize=(30, 10))

extent = [-1, 1, -1, 1]

axes[0].imshow(potential_highres, origin='lower', extent=extent)
axes[0].set_title('Electric Potential')
axes[0].set_xlabel('X direction')
axes[0].set_ylabel('Y direction')
axes[1].imshow(grad_x_highres, origin='lower', extent=extent)
axes[1].set_title('X Gradient')
axes[1].set_xlabel('X direction')
axes[1].set_ylabel('Y direction')
axes[2].imshow(grad_y_highres, origin='lower', extent=extent)
axes[2].set_title('Y Gradient')
axes[2].set_xlabel('X direction')
axes[2].set_ylabel('Y direction')
# linear_query = query_solution(np.zeros(np.shape(high_res_x)), high_res_y, coord_x, coord_y, potential_matrix)
# axes[3].plot(high_res_x, linear_query)
plt.show()


# # Approximate the Laplacian of the system
# Which should give an esimation of the charge density

# In[424]:


from scipy.signal import convolve2d

# These seem to give the same result
laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
# laplacian_kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]])

# Fill nan values with zeros instead so that the convolution can happen
potential_highres_filled = np.copy(potential_highres)
potential_highres_filled[np.isnan(potential_highres_filled)] = 0

laplacian = convolve2d(potential_highres_filled, laplacian_kernel, mode='same')

fig = plt.figure(figsize=(10, 10))
plt.imshow(laplacian, origin='lower')
plt.colorbar()
plt.show()


# In[425]:


print(np.sum(laplacian))

y_margin = 20

print(np.sum(laplacian[y_margin:-y_margin, :]))


x_margin = 10
x_middle = int(laplacian.shape[0] / 2)

cut_sides = 10  # Cut off the sides in x
plt.imshow(laplacian[y_margin:-y_margin, cut_sides:-cut_sides], origin='lower')
plt.colorbar()
plt.show()

plt.imshow(laplacian[y_margin:-y_margin, (x_middle - x_margin):(x_middle + x_margin)])
plt.show()

charge_center = np.sum(laplacian[y_margin:-y_margin, (x_middle - x_margin):(x_middle + x_margin)])
charge_left = np.sum(laplacian[y_margin:-y_margin, cut_sides:(x_middle - x_margin)])
charge_right = np.sum(laplacian[y_margin:-y_margin, (x_middle + x_margin):-cut_sides])
print(f"Sum over charge in the middle: {np.around(charge_center, 4)}")
print(f"Sum over charge on the left: {np.around(charge_left, 4)}")
print(f"Sum over charge on the right: {np.around(charge_right, 4)}")
print(f"Left + Right + Center: {np.around(charge_left + charge_right + charge_center, 4)}")
print(f"(Left + Right + Center)/center: {np.around((charge_left + charge_right + charge_center) / (charge_center), 4)}")


plt.imshow(laplacian[y_margin:-y_margin, :cut_sides], origin='lower')

