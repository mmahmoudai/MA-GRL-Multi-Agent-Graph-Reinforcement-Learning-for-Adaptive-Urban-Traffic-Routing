"""
Generate MA-GRL Architecture Diagram for Publication

Creates a professional neural network architecture diagram showing:
- Input layer (road network graph)
- GAT Encoder (3 layers with attention)
- Policy and Value heads
- Multi-agent coordination
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.patches import ConnectionPatch
import numpy as np
from pathlib import Path

# Set publication quality
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,  # Use TrueType fonts to prevent character code corruption
})

def draw_rounded_box(ax, xy, width, height, label, color, fontsize=8, text_color='white'):
    """Draw a rounded rectangle with centered label."""
    x, y = xy
    box = FancyBboxPatch((x, y), width, height,
                         boxstyle="round,pad=0.02,rounding_size=0.1",
                         facecolor=color, edgecolor='black', linewidth=1.5)
    ax.add_patch(box)
    ax.text(x + width/2, y + height/2, label,
            ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color=text_color)
    return box

def draw_arrow(ax, start, end, color='black', style='->', lw=1.5):
    """Draw an arrow between two points."""
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw))

def draw_graph_node(ax, center, radius, label, color='#E8F5E9'):
    """Draw a graph node."""
    circle = Circle(center, radius, facecolor=color, edgecolor='#2E7D32', linewidth=1.5)
    ax.add_patch(circle)
    ax.text(center[0], center[1], label, ha='center', va='center', fontsize=7, fontweight='bold')

def create_architecture_diagram():
    """Create the main architecture diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.set_aspect('equal')
    ax.axis('off')

    # Colors
    colors = {
        'input': '#E3F2FD',      # Light blue
        'gat': '#10B981',        # Emerald green
        'gat_light': '#D1FAE5',  # Light green
        'policy': '#3B82F6',     # Blue
        'value': '#8B5CF6',      # Purple
        'output': '#F59E0B',     # Amber
        'agent': '#EF4444',      # Red
        'coord': '#EC4899',      # Pink
    }

    # ==================== INPUT SECTION ====================
    # Title
    ax.text(1.5, 7.5, 'Input', fontsize=11, fontweight='bold', ha='center')

    # Road Network Graph visualization
    ax.text(1.5, 7.1, 'Road Network $\mathcal{G} = (\mathcal{V}, \mathcal{E})$',
            fontsize=8, ha='center', style='italic')

    # Draw mini graph
    nodes = [(0.8, 6.2), (1.5, 6.6), (2.2, 6.2), (1.5, 5.6), (1.0, 5.2), (2.0, 5.2)]
    edges = [(0, 1), (1, 2), (0, 3), (2, 3), (3, 4), (3, 5), (4, 5)]

    for i, (x, y) in enumerate(nodes):
        draw_graph_node(ax, (x, y), 0.15, f'$v_{i}$', colors['input'])

    for i, j in edges:
        ax.plot([nodes[i][0], nodes[j][0]], [nodes[i][1], nodes[j][1]],
                'k-', linewidth=1, alpha=0.5)

    # Edge features box
    draw_rounded_box(ax, (0.5, 4.3), 2.0, 0.7,
                     'Edge Features\n$\\mathbf{x}_e \\in \\mathbb{R}^5$',
                     colors['input'], fontsize=7, text_color='black')
    ax.text(1.5, 3.9, '(speed, density, queue,\ncapacity, length)',
            fontsize=6, ha='center', style='italic', color='gray')

    # ==================== GAT ENCODER ====================
    ax.text(4.5, 7.5, 'GAT Encoder', fontsize=11, fontweight='bold', ha='center')

    # Input projection
    draw_rounded_box(ax, (3.5, 6.5), 2.0, 0.6,
                     'Linear Projection\n$\\mathbb{R}^5 \\rightarrow \\mathbb{R}^{128}$',
                     '#94A3B8', fontsize=7, text_color='black')

    # GAT Layers
    for i, y in enumerate([5.6, 4.7, 3.8]):
        layer_color = colors['gat'] if i < 3 else colors['gat_light']
        draw_rounded_box(ax, (3.5, y), 2.0, 0.7,
                        f'GAT Layer {i+1}\n8 heads, dim=128',
                        layer_color, fontsize=7)

        # Add attention visualization
        if i == 0:
            ax.text(5.7, y + 0.35, '$\\alpha_{e,e\'}$', fontsize=7, color=colors['gat'])

    # Residual connections
    for y in [5.95, 5.05, 4.15]:
        ax.annotate('', xy=(5.6, y-0.35), xytext=(5.6, y+0.35),
                   arrowprops=dict(arrowstyle='->', color='gray',
                                  connectionstyle='arc3,rad=0.3', lw=1))
        ax.text(5.85, y, '+', fontsize=10, color='gray', fontweight='bold')

    # Dropout
    draw_rounded_box(ax, (3.5, 3.0), 2.0, 0.5,
                    'Dropout (p=0.1)',
                    '#CBD5E1', fontsize=7, text_color='black')

    # Output embedding
    ax.text(4.5, 2.5, '$\\mathbf{h}_e^{(L)} \\in \\mathbb{R}^{128}$',
            fontsize=8, ha='center', style='italic')

    # ==================== POLICY & VALUE HEADS ====================
    ax.text(8.5, 7.5, 'Actor-Critic Heads', fontsize=11, fontweight='bold', ha='center')

    # Policy Network (Actor)
    draw_rounded_box(ax, (7.0, 6.3), 1.8, 0.6,
                    'Policy MLP\n[128→256→64]',
                    colors['policy'], fontsize=7)
    draw_rounded_box(ax, (7.0, 5.5), 1.8, 0.5,
                    'Softmax',
                    '#60A5FA', fontsize=7)
    draw_rounded_box(ax, (7.0, 4.7), 1.8, 0.6,
                    'Action Probs\n$\\pi_\\theta(a|o)$',
                    colors['output'], fontsize=7, text_color='black')

    # Value Network (Critic)
    draw_rounded_box(ax, (9.2, 6.3), 1.8, 0.6,
                    'Value MLP\n[128→256→64]',
                    colors['value'], fontsize=7)
    draw_rounded_box(ax, (9.2, 5.5), 1.8, 0.5,
                    'Mean Pool',
                    '#A78BFA', fontsize=7)
    draw_rounded_box(ax, (9.2, 4.7), 1.8, 0.6,
                    'State Value\n$V_\\phi(s)$',
                    colors['output'], fontsize=7, text_color='black')

    # ==================== MULTI-AGENT SECTION ====================
    ax.text(8.5, 4.0, 'Multi-Agent Coordination', fontsize=10, fontweight='bold', ha='center')

    # Agent boxes
    for i, x in enumerate([7.2, 8.5, 9.8]):
        draw_rounded_box(ax, (x-0.4, 3.2), 0.8, 0.5,
                        f'Agent {i+1}',
                        colors['agent'], fontsize=6)

    # Coordination reward
    draw_rounded_box(ax, (7.5, 2.4), 2.0, 0.6,
                    'Coordination Reward\n$r^{coord}_t$',
                    colors['coord'], fontsize=7)

    # Environment
    draw_rounded_box(ax, (7.5, 1.4), 2.0, 0.7,
                    'SUMO Environment\n(Traffic Simulator)',
                    '#6B7280', fontsize=7)

    # ==================== ARROWS ====================
    # Input to GAT
    draw_arrow(ax, (2.5, 5.8), (3.5, 6.8), lw=1.5)
    draw_arrow(ax, (2.5, 4.6), (3.5, 4.1), lw=1.5)

    # GAT internal
    draw_arrow(ax, (4.5, 6.5), (4.5, 6.3), lw=1.5)
    for y in [5.6, 4.7, 3.8]:
        draw_arrow(ax, (4.5, y+0.7), (4.5, y+0.85), lw=1)
    draw_arrow(ax, (4.5, 3.5), (4.5, 3.8), lw=1)

    # GAT to heads
    draw_arrow(ax, (5.5, 3.3), (7.0, 6.6), lw=1.5)
    draw_arrow(ax, (5.5, 3.3), (9.2, 6.6), lw=1.5)

    # Policy head internal
    draw_arrow(ax, (7.9, 6.3), (7.9, 6.0), lw=1)
    draw_arrow(ax, (7.9, 5.5), (7.9, 5.3), lw=1)

    # Value head internal
    draw_arrow(ax, (10.1, 6.3), (10.1, 6.0), lw=1)
    draw_arrow(ax, (10.1, 5.5), (10.1, 5.3), lw=1)

    # To agents
    draw_arrow(ax, (7.9, 4.7), (7.6, 3.7), lw=1)
    draw_arrow(ax, (7.9, 4.7), (8.9, 3.7), lw=1)
    draw_arrow(ax, (7.9, 4.7), (10.2, 3.7), lw=1)

    # Agent to coordination
    for x in [7.6, 8.9, 10.2]:
        draw_arrow(ax, (x, 3.2), (8.5, 3.0), color=colors['coord'], lw=1)

    # Coordination to environment
    draw_arrow(ax, (8.5, 2.4), (8.5, 2.1), lw=1.5)

    # Environment feedback loop
    ax.annotate('', xy=(6.5, 5.0), xytext=(7.5, 1.7),
               arrowprops=dict(arrowstyle='->', color='gray',
                              connectionstyle='arc3,rad=-0.5', lw=1.5, linestyle='--'))
    ax.text(6.0, 3.5, 'obs', fontsize=7, color='gray', rotation=60)

    # ==================== LEGEND ====================
    legend_elements = [
        mpatches.Patch(facecolor=colors['gat'], edgecolor='black', label='GAT Encoder'),
        mpatches.Patch(facecolor=colors['policy'], edgecolor='black', label='Policy Network'),
        mpatches.Patch(facecolor=colors['value'], edgecolor='black', label='Value Network'),
        mpatches.Patch(facecolor=colors['coord'], edgecolor='black', label='Coordination'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=7,
              framealpha=0.9, ncol=2)

    # Title
    ax.text(6.0, 8.0, 'MA-GRL: Multi-Agent Graph Reinforcement Learning Architecture',
            fontsize=12, fontweight='bold', ha='center')

    # Parameter count annotation
    ax.text(11.5, 1.0, 'Total Parameters:\n~497K', fontsize=8, ha='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    return fig


def create_gat_detail_diagram():
    """Create detailed GAT attention mechanism diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 5)
    ax.set_aspect('equal')
    ax.axis('off')

    colors = {
        'node': '#E8F5E9',
        'attention': '#10B981',
        'concat': '#3B82F6',
    }

    # Title
    ax.text(4, 4.7, 'Graph Attention Mechanism (GATv2)',
            fontsize=11, fontweight='bold', ha='center')

    # Central node
    center = (4, 2.5)
    draw_graph_node(ax, center, 0.3, '$e$', colors['node'])

    # Neighbor nodes
    neighbors = [(2, 3.5), (2, 1.5), (6, 3.5), (6, 1.5), (4, 4.2), (4, 0.8)]
    for i, pos in enumerate(neighbors):
        draw_graph_node(ax, pos, 0.25, f"$e'_{i+1}$", '#FEF3C7')
        # Draw edge with attention weight
        ax.plot([center[0], pos[0]], [center[1], pos[1]],
                color=colors['attention'], linewidth=2, alpha=0.6)
        # Attention weight label
        mid = ((center[0]+pos[0])/2, (center[1]+pos[1])/2)
        ax.text(mid[0], mid[1], f'$\\alpha_{{{i+1}}}$', fontsize=7,
                color=colors['attention'], fontweight='bold')

    # Equations - simplified for matplotlib compatibility
    eq_y = 0.3
    ax.text(4, eq_y,
            r'$\alpha_{ij} = \mathrm{softmax}_j\left(\mathbf{a}^T \cdot \mathrm{LeakyReLU}(\mathbf{W}[\mathbf{h}_i \| \mathbf{h}_j])\right)$',
            fontsize=9, ha='center')

    return fig


def main():
    """Generate all architecture diagrams."""
    output_path = Path(__file__).parent.parent / 'outputs' / 'publication_corrected'
    output_path.mkdir(parents=True, exist_ok=True)

    print("Generating MA-GRL Architecture Diagram...")
    fig = create_architecture_diagram()
    fig.savefig(output_path / 'fig_architecture.pdf', bbox_inches='tight')
    fig.savefig(output_path / 'fig_architecture.png', bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path / 'fig_architecture.pdf'}")

    print("\nGenerating GAT Detail Diagram...")
    fig2 = create_gat_detail_diagram()
    fig2.savefig(output_path / 'fig_gat_detail.pdf', bbox_inches='tight')
    fig2.savefig(output_path / 'fig_gat_detail.png', bbox_inches='tight')
    plt.close(fig2)
    print(f"Saved: {output_path / 'fig_gat_detail.pdf'}")

    print("\nDone!")
    return output_path


if __name__ == '__main__':
    main()
