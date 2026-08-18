# -*- coding: utf-8 -*-
"""
Created on Sun Aug 16 17:08:47 2026

@author: lifep
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- Figure Settings ---
fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

# --- Helper Functions for Drawing ---
def draw_box(ax, text, xy, width, height, facecolor, edgecolor):
    box = patches.FancyBboxPatch((xy[0] - width/2, xy[1] - height/2), width, height, 
                                 boxstyle="round,pad=0.02,rounding_size=0.02",
                                 facecolor=facecolor, edgecolor=edgecolor, linewidth=2.5)
    ax.add_patch(box)
    ax.text(xy[0], xy[1], text, ha='center', va='center', fontsize=11, 
            fontweight='bold' if 'Block' in text or 'Feature' in text else 'normal',
            family='sans-serif')

def draw_arrow(ax, xy_from, xy_to):
    ax.annotate("", xy=xy_to, xytext=xy_from,
                arrowprops=dict(arrowstyle="->,head_width=0.4,head_length=0.6", lw=2.5, color="black"))

# --- Define Architecture Flow ---

# Inputs
draw_box(ax, "Input Comodulogram\nAlpha-Gamma Region\nShape: (1, 91, 66)", (0.25, 0.9), 0.35, 0.1, '#e1f5fe', '#01579b')
draw_box(ax, "Clinical Metadata\nNormalized Age & Binary Sex\nShape: (2)", (0.75, 0.9), 0.35, 0.1, '#e1f5fe', '#01579b')

# CNN Blocks
draw_box(ax, "Conv Block 1\nConv2d(1, 16, 3x3) -> BatchNorm -> ReLU\nMaxPool2d(2x2)\nShape: (16, 45, 33)", (0.25, 0.7), 0.38, 0.12, '#e8f5e9', '#2e7d32')
draw_box(ax, "Conv Block 2\nConv2d(16, 32, 3x3) -> BatchNorm -> ReLU\nMaxPool2d(2x2)\nShape: (32, 22, 16)", (0.25, 0.5), 0.38, 0.12, '#e8f5e9', '#2e7d32')
draw_box(ax, "Conv Block 3\nConv2d(32, 64, 3x3) -> BatchNorm -> ReLU\nMaxPool2d(2x2)\nShape: (64, 11, 8)", (0.25, 0.3), 0.38, 0.12, '#e8f5e9', '#2e7d32')

# Flatten
draw_box(ax, "Flatten Operation\nShape: (5632)", (0.25, 0.1), 0.35, 0.08, '#e8f5e9', '#2e7d32')

# Fusion & Classifier
draw_box(ax, "Concatenation\nShape: (5634)", (0.75, 0.7), 0.35, 0.08, '#f3e5f5', '#4a148c')
draw_box(ax, "Dense Block 1\nLinear(5634, 512) -> BatchNorm -> ReLU\nDropout(p=0.6)\nShape: (512)", (0.75, 0.5), 0.38, 0.12, '#fff3e0', '#e65100')
draw_box(ax, "Dense Block 2\nLinear(512, 128) -> BatchNorm -> ReLU\nDropout(p=0.6)\nShape: (128)", (0.75, 0.3), 0.38, 0.12, '#fff3e0', '#e65100')
draw_box(ax, "Output Logit\nLinear(128, 1)\nShape: (1)", (0.75, 0.1), 0.35, 0.08, '#ffebee', '#b71c1c')

# Arrows - CNN Path (Vertical)
draw_arrow(ax, (0.25, 0.85), (0.25, 0.76))
draw_arrow(ax, (0.25, 0.64), (0.25, 0.56))
draw_arrow(ax, (0.25, 0.44), (0.25, 0.36))
draw_arrow(ax, (0.25, 0.24), (0.25, 0.14))

# Arrows - Fusion Path (Vertical)
draw_arrow(ax, (0.75, 0.85), (0.75, 0.74))
draw_arrow(ax, (0.75, 0.66), (0.75, 0.56))
draw_arrow(ax, (0.75, 0.44), (0.75, 0.36))
draw_arrow(ax, (0.75, 0.24), (0.75, 0.14))

# The "L-Shaped" Arrow (Flatten -> Concatenation)
# Line going right from Flatten
ax.plot([0.425, 0.575], [0.1, 0.1], color="black", lw=2.5) 
# Line going up to Concatenation
ax.plot([0.575, 0.575], [0.1, 0.7], color="black", lw=2.5) 
# Arrow head pointing into the Concatenation box
ax.annotate("", xy=(0.575, 0.7), xytext=(0.575, 0.69), arrowprops=dict(arrowstyle="->,head_width=0.4,head_length=0.6", lw=2.5, color="black"))

plt.title("Alpha-Gamma Multi-Modal Micro-CNN Architecture", fontsize=18, fontweight='bold', y=1.02)
plt.savefig('micro_cnn_architecture.png', bbox_inches='tight')
print("SUCCESS: Architecture diagram saved as 'micro_cnn_architecture.png'")
plt.show()