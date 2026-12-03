import numpy as np
import matplotlib.pyplot as plt

# 1. CONSTANTS & AIRPORT COORDINATES (Degrees -> Radians)
R = 6371.0  # Mean Earth radius in km

lat1_deg, lon1_deg = 40.6399, -73.7787   # JFK (New York)
lat2_deg, lon2_deg = 35.7686, 140.3887   # NRT (Tokyo Narita)

phi1, lam1 = np.radians(lat1_deg), np.radians(lon1_deg)
phi2, lam2 = np.radians(lat2_deg), np.radians(lon2_deg)

# Shortest westward longitude difference (crossing the Pacific / International Date Line)
d_lam = (lam2 - lam1)
if d_lam > np.pi:
    d_lam -= 2 * np.pi
elif d_lam < -np.pi:
    d_lam += 2 * np.pi

# 2. GREAT CIRCLE MODEL (3D Vector Dot Product)
def latlon_to_xyz(phi, lam, radius=1.0):
    x = radius * np.cos(phi) * np.cos(lam)
    y = radius * np.cos(phi) * np.sin(lam)
    z = radius * np.sin(phi)
    return np.array([x, y, z])

r_jfk = latlon_to_xyz(phi1, lam1, radius=1.0)
r_nrt = latlon_to_xyz(phi2, lam2, radius=1.0)

# Central angle theta and Great Circle distance
cos_theta = np.dot(r_jfk, r_nrt)
theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
d_gc = R * theta

# Generate 200 points along the Great Circle using Spherical Linear Interpolation (SLERP)
t = np.linspace(0, 1, 200)
gc_xyz = np.array([
    (np.sin((1 - ti) * theta) / np.sin(theta)) * r_jfk +
    (np.sin(ti * theta) / np.sin(theta)) * r_nrt
    for ti in t
])

# Convert GC 3D points back to (lat, lon) for the Mercator projection
gc_phi = np.arcsin(gc_xyz[:, 2])
gc_lam = np.arctan2(gc_xyz[:, 1], gc_xyz[:, 0])

# 3. RHUMB LINE MODEL (Integral Calculus Formula)
# Isometric latitude difference: d_psi = ln(tan(pi/4 + phi2/2) / tan(pi/4 + phi1/2))
d_psi = np.log(np.tan(np.pi / 4 + phi2 / 2) / np.tan(np.pi / 4 + phi1 / 2))

# Constant compass bearing beta
beta = np.arctan2(d_lam, d_psi)
d_phi = phi2 - phi1

# Rhumb line distance
d_rl = R * abs(d_phi / np.cos(beta))

# Generate 200 points along the Rhumb Line
rl_phi = np.linspace(phi1, phi2, 200)
rl_psi = np.log(np.tan(np.pi / 4 + rl_phi / 2))
psi1 = np.log(np.tan(np.pi / 4 + phi1 / 2))
rl_lam = lam1 + np.tan(beta) * (rl_psi - psi1)

# Wrap longitudes cleanly into [0, 360) for continuous Pacific plotting
def wrap_deg_pacific(lam_rad):
    deg = np.degrees(lam_rad)
    return np.where(deg < 0, deg + 360, deg)

rl_xyz = np.array([latlon_to_xyz(p, l, radius=1.0) for p, l in zip(rl_phi, rl_lam)])

# Print exact numerical results for your IA
print(f"Central Angle (theta): {np.degrees(theta):.4f} deg ({theta:.5f} rad)")
print(f"Great Circle Distance: {d_gc:.2f} km")
print(f"Rhumb Line Bearing:    {np.degrees(beta) % 360:.2f} deg")
print(f"Rhumb Line Distance:   {d_rl:.2f} km")
print(f"Distance Saved:        {d_rl - d_gc:.2f} km ({(1 - d_gc/d_rl)*100:.2f}%)")

# 4. PLOT 1: 3D SPHERICAL VECTOR & PATH VISUALIZATION
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Wireframe Earth Sphere
u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
xs = np.cos(u) * np.sin(v)
ys = np.sin(u) * np.sin(v)
zs = np.cos(v)
ax.plot_wireframe(xs, ys, zs, color='lightgray', alpha=0.35, linewidth=0.6)

# Coordinate Axes (x, y, z)
ax.plot([-1.2, 1.2], [0, 0], [0, 0], 'k--', alpha=0.3, linewidth=0.8)
ax.plot([0, 0], [-1.2, 1.2], [0, 0], 'k--', alpha=0.3, linewidth=0.8)
ax.plot([0, 0], [0, 0], [-1.2, 1.2], 'k--', alpha=0.3, linewidth=0.8)
ax.text(0, 0, 1.25, 'North Pole (+z)', fontsize=9, ha='center')

# Position Vectors r_JFK and r_NRT from Origin
ax.plot([0, r_jfk[0]], [0, r_jfk[1]], [0, r_jfk[2]], 'k-', linewidth=1.5, label=r'Position Vectors ($\vec{r}_{JFK}, \vec{r}_{NRT}$)')
ax.plot([0, r_nrt[0]], [0, r_nrt[1]], [0, r_nrt[2]], 'k-', linewidth=1.5)

# Great Circle vs Rhumb Line Curves
ax.plot(gc_xyz[:, 0], gc_xyz[:, 1], gc_xyz[:, 2], color='#1f77b4', linewidth=2.8, label=f'Great Circle ({d_gc:,.0f} km)')
ax.plot(rl_xyz[:, 0], rl_xyz[:, 1], rl_xyz[:, 2], color='#d62728', linestyle='--', linewidth=2.5, label=f'Rhumb Line ({d_rl:,.0f} km)')

# Airport Markers
ax.scatter(*r_jfk, color='black', s=60, zorder=5)
ax.scatter(*r_nrt, color='black', s=60, zorder=5)
ax.text(r_jfk[0]*1.08, r_jfk[1]*1.08, r_jfk[2]*1.08, 'JFK', fontweight='bold')
ax.text(r_nrt[0]*1.08, r_nrt[1]*1.08, r_nrt[2]*1.08, 'NRT', fontweight='bold')

# Set camera angle to frame the North Pacific clearly
ax.view_init(elev=35, azim=135)
ax.set_box_aspect([1, 1, 1])
ax.set_xlabel('X (Prime Meridian)')
ax.set_ylabel('Y (90° E)')
ax.set_zlabel('Z (Polar Axis)')
ax.set_title('3D Vector Model: Great Circle vs. Rhumb Line (JFK to NRT)', pad=15)
ax.legend(loc='upper left')
plt.tight_layout()
plt.savefig('figure1_3d_sphere.png', dpi=300)
plt.show()

# 5. PLOT 2: MERCATOR PROJECTION COMPARISON
fig2, ax2 = plt.subplots(figsize=(10, 5))

def mercator_y(phi_rad):
    return np.log(np.tan(np.pi / 4 + phi_rad / 2))

gc_lon_plot = wrap_deg_pacific(gc_lam)
rl_lon_plot = wrap_deg_pacific(rl_lam)

ax2.plot(gc_lon_plot, mercator_y(gc_phi), color='#1f77b4', linewidth=2.5, label=f'Great Circle ({d_gc:,.0f} km)')
ax2.plot(rl_lon_plot, mercator_y(rl_phi), color='#d62728', linestyle='--', linewidth=2.2, label=f'Rhumb Line ({d_rl:,.0f} km)')

ax2.scatter([gc_lon_plot[0], gc_lon_plot[-1]], [mercator_y(phi1), mercator_y(phi2)], color='black', zorder=5)
ax2.text(gc_lon_plot[0]-3, mercator_y(phi1), 'JFK (73.8° W)', ha='right', va='center', fontweight='bold')
ax2.text(gc_lon_plot[-1]+3, mercator_y(phi2), 'NRT (140.4° E)', ha='left', va='center', fontweight='bold')

# Format Y-axis ticks back into Latitude degrees
lat_ticks = [20, 30, 40, 50, 60, 70]
ax2.set_yticks([mercator_y(np.radians(lt)) for lt in lat_ticks])
ax2.set_yticklabels([f'{lt}° N' for lt in lat_ticks])

# Format X-axis ticks cleanly across the International Date Line
lon_ticks = [140, 160, 180, 200, 220, 240, 260, 280]
lon_labels = ['140° E', '160° E', '180°', '160° W', '140° W', '120° W', '100° W', '80° W']
ax2.set_xticks(lon_ticks)
ax2.set_xticklabels(lon_labels)

ax2.grid(True, linestyle=':', alpha=0.6)
ax2.set_xlabel('Longitude')
ax2.set_ylabel('Latitude (Mercator Scale)')
ax2.set_title('Mercator Projection: Constant Bearing (Straight) vs. Shortest Path (Curved)')
ax2.legend()
plt.tight_layout()
plt.savefig('figure2_mercator.png', dpi=300)
plt.show()