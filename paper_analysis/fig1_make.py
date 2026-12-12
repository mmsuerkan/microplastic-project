# Fig. 1 rebuild: (A) experimental-setup schematic + (B) existing trajectory-metrics
# illustration with an added epsilon label. Every dimension drawn in (A) is stated in
# §2.2 of the manuscript; nothing is invented.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import numpy as np
from PIL import Image

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'STIXGeneral']
plt.rcParams['mathtext.fontset'] = 'stix'

fig = plt.figure(figsize=(12.6, 6.6), dpi=220)
axA = fig.add_axes([0.015, 0.02, 0.40, 0.90])
axB = fig.add_axes([0.44, 0.02, 0.55, 0.90])

# ---------------- Panel A: setup schematic (metres, to scale) ----------------
axA.set_xlim(-0.85, 1.05)
axA.set_ylim(-0.12, 3.35)
axA.set_aspect('auto')
axA.axis('off')

R = 0.15            # column inner half-width (0.30 m ID)
Z0, Z1 = 0.5, 3.0   # column bottom / top (2.5 m tall on 0.5 m frame)
WS = 2.90           # water surface (a little below the rim; level not specified)

# steel frame (0.5 m)
axA.add_patch(mp.Rectangle((-R-0.03, 0.0), 2*R+0.06, Z0, fill=False,
                           hatch='///', edgecolor='0.45', linewidth=1.0))
# water fill
axA.add_patch(mp.Rectangle((-R, Z0), 2*R, WS-Z0, facecolor='#d6eaf8',
                           edgecolor='none', zorder=1))
# column walls
axA.plot([-R, -R], [Z0, Z1], color='k', lw=1.6, zorder=3)
axA.plot([ R,  R], [Z0, Z1], color='k', lw=1.6, zorder=3)
axA.add_patch(mp.Ellipse((0, Z1), 2*R, 0.10, fill=False, edgecolor='k', lw=1.2, zorder=3))
axA.add_patch(mp.Ellipse((0, Z0), 2*R, 0.10, fill=False, edgecolor='k',
                         lw=1.2, linestyle='-', zorder=3))
# water surface ellipse
axA.add_patch(mp.Ellipse((0, WS), 2*R, 0.09, facecolor='#aed6f1',
                         edgecolor='#5dade2', lw=1.0, zorder=2))

# release point 3-4 cm below the surface (vacuum tweezers)
zrel = WS - 0.035
axA.plot([0], [zrel], 'o', color='#1f4fd8', ms=5, zorder=5)
axA.annotate('release point\n(vacuum tweezers,\n3–4 cm below surface)',
             xy=(0.0, zrel), xytext=(0.30, 3.12), fontsize=9.5,
             arrowprops=dict(arrowstyle='-', color='0.3', lw=0.8), va='center')

# trajectory: gentle helix projection from release down through the section
zz = np.linspace(zrel, 0.62, 300)
xx = 0.05*np.sin(9.0*(zrel-zz)) * np.clip((zrel-zz)/0.5, 0, 1)
axA.plot(xx, zz, color='#1f4fd8', lw=1.6, zorder=4)
axA.plot([xx[-1]], [zz[-1]], 'o', color='#1f4fd8', ms=5, zorder=5)

# measurement section: two marked lines 28.5 cm apart
zm1, zm2 = 1.00, 1.285
for zm in (zm1, zm2):
    axA.plot([-R, R], [zm, zm], color='#c0392b', lw=1.4, zorder=4)
axA.annotate('', xy=(-R-0.10, zm2), xytext=(-R-0.10, zm1),
             arrowprops=dict(arrowstyle='<->', color='k', lw=1.0))
axA.text(-R-0.15, (zm1+zm2)/2, 'measurement\nsection\n28.5 cm',
         fontsize=9.5, ha='right', va='center')

# labels: column & frame
axA.annotate('plexiglass column\n2.5 m tall,\n0.30 m inner diameter',
             xy=(R, 2.35), xytext=(0.33, 2.42), fontsize=9.5,
             arrowprops=dict(arrowstyle='-', color='0.3', lw=0.8), va='center')
axA.text(0.0, -0.075, 'steel frame (0.5 m)', fontsize=9.5, ha='center', va='top')
axA.annotate('water surface', xy=(-R*0.6, WS+0.02), xytext=(-0.80, 3.12),
             fontsize=9.5, arrowprops=dict(arrowstyle='-', color='0.3', lw=0.8),
             va='center')

# ANG camera in elevation (views along X, records the Y-Z plane)
zc = (zm1+zm2)/2
axA.add_patch(mp.Rectangle((0.52, zc-0.10), 0.26, 0.20, facecolor='0.25',
                           edgecolor='k', zorder=4))
axA.add_patch(mp.Polygon([[0.52, zc-0.055], [0.52, zc+0.055], [0.44, zc]],
                         facecolor='0.25', edgecolor='k', zorder=4))
axA.plot([0.44, R], [zc, zc], color='0.45', lw=0.9, ls='--', zorder=3)
axA.text(0.65, zc+0.14, 'ANG camera\n(Y–Z plane)', fontsize=9.5,
         ha='center', va='bottom')

# elevation axes (X-Z)
ox, oz = -0.72, 0.10
axA.annotate('', xy=(ox+0.22, oz), xytext=(ox, oz),
             arrowprops=dict(arrowstyle='->', lw=1.2))
axA.annotate('', xy=(ox, oz+0.30), xytext=(ox, oz),
             arrowprops=dict(arrowstyle='->', lw=1.2))
axA.text(ox+0.25, oz, 'X', fontsize=11, style='italic', va='center')
axA.text(ox, oz+0.34, 'Z', fontsize=11, style='italic', ha='center')

# --- top-view inset: the 90 deg dual-camera arrangement ---
axT = fig.add_axes([0.28, 0.035, 0.135, 0.26])
axT.set_xlim(-0.62, 0.68); axT.set_ylim(-0.68, 0.66)
axT.set_aspect('equal'); axT.axis('off')
axT.add_patch(mp.Circle((0, 0), R, facecolor='#d6eaf8', edgecolor='k', lw=1.4))
axT.add_patch(mp.Circle((0, 0), 0.012, facecolor='k'))
# MAK on -Y looking +Y (records X-Z); ANG on -X looking +X (records Y-Z)
def cam_top(ax, cx, cy, angle_deg, label, lx, ly):
    t = mp.Rectangle((-0.09, -0.055), 0.18, 0.11, facecolor='0.25', edgecolor='k')
    tr = matplotlib.transforms.Affine2D().rotate_deg(angle_deg).translate(cx, cy) + ax.transData
    t.set_transform(tr)
    ax.add_patch(t)
    ax.text(lx, ly, label, fontsize=9, ha='center', va='center')
# ANG on +X (matches the elevation view), MAK on -Y
cam_top(axT, 0.0, -0.42, 0, 'MAK\n(X–Z)', 0.0, -0.60)
cam_top(axT, 0.42, 0.0, 90, 'ANG\n(Y–Z)', 0.44, 0.24)
axT.plot([0, 0], [-0.36, -R], color='0.45', lw=0.9, ls='--')
axT.plot([R, 0.36], [0, 0], color='0.45', lw=0.9, ls='--')
axT.add_patch(mp.Arc((0, 0), 0.56, 0.56, theta1=270, theta2=360,
                     edgecolor='k', lw=1.0))
axT.text(0.24, -0.34, '90°', fontsize=10)
# axes cross in the free corner
axT.annotate('', xy=(-0.30, 0.34), xytext=(-0.52, 0.34),
             arrowprops=dict(arrowstyle='->', lw=1.0))
axT.annotate('', xy=(-0.52, 0.56), xytext=(-0.52, 0.34),
             arrowprops=dict(arrowstyle='->', lw=1.0))
axT.text(-0.25, 0.34, 'X', fontsize=10, style='italic', va='center')
axT.text(-0.52, 0.60, 'Y', fontsize=10, style='italic', ha='center')
axT.set_title('top view', fontsize=9.5, pad=2)

# ---------------- Panel B: existing illustration + epsilon label ----------------
im = Image.open('v6_unpacked/word/media/image1.png')
w, h = im.size
im2 = im.crop((0, 95, w, h))          # drop the internal "Trajectory Metrics Illustration" title
axB.imshow(im2)
axB.axis('off')
# epsilon: slope of the mean (dotted) trajectory, eps = delta/dz
axB.annotate(r'$\varepsilon=\delta/\Delta z$', xy=(810, 865), xytext=(1040, 985),
             fontsize=15, color='#1a7a1a',
             arrowprops=dict(arrowstyle='->', color='#1a7a1a', lw=1.2))

# panel tags
fig.text(0.02, 0.955, '(A)', fontsize=15, fontweight='bold')
fig.text(0.445, 0.955, '(B)', fontsize=15, fontweight='bold')

fig.savefig('fig1_new.png', dpi=220, facecolor='white')
print('saved', Image.open('fig1_new.png').size)
