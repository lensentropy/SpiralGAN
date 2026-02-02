# -*- coding: utf-8 -*-
"""
MCM 2026 Problem A: Battery Modeling Architecture Diagram
Showing the multi-physics coupling structure
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Ellipse, Polygon
import numpy as np

plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def create_architecture_diagram():
    """Create the model architecture diagram"""
    
    fig, ax = plt.subplots(1, 1, figsize=(24, 16))
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 16)
    ax.axis('off')
    
    # Professional color scheme
    colors = {
        'input': '#3498DB',
        'physics_core': '#E74C3C',
        'thermal': '#E67E22',
        'aging': '#9B59B6',
        'output': '#27AE60',
        'optim': '#16A085',
        'device': '#2980B9',
        'coupling': '#F39C12',
        'bg': '#ECF0F1',
        'dark': '#2C3E50'
    }
    
    def draw_rounded_box(x, y, w, h, color, alpha=0.9):
        box = FancyBboxPatch((x, y), w, h,
                            boxstyle="round,pad=0.02,rounding_size=0.15",
                            facecolor=color, edgecolor='white',
                            linewidth=2, alpha=alpha)
        ax.add_patch(box)
        return box
    
    def draw_ellipse(x, y, w, h, color, alpha=0.9):
        ellipse = Ellipse((x, y), w, h, facecolor=color, edgecolor='white',
                         linewidth=2, alpha=alpha)
        ax.add_patch(ellipse)
        return ellipse
    
    def draw_arrow(x1, y1, x2, y2, color='#34495E', style='-|>', lw=2, rad=0):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                  connectionstyle=f"arc3,rad={rad}"))
    
    def draw_bidirectional(x1, y1, x2, y2, color='#F39C12', lw=2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='<->', color=color, lw=lw))
    
    # ==================== TITLE ====================
    ax.text(12, 15.5, 'Behavior-Physics Coupled Battery Modeling Architecture',
           ha='center', fontsize=18, weight='bold', color=colors['dark'])
    ax.text(12, 15.0, 'MCM 2026 Problem A: Smartphone Battery Discharge Model',
           ha='center', fontsize=12, color='#7F8C8D', style='italic')
    
    # ==================== INPUT LAYER ====================
    ax.text(2.5, 14.2, 'INPUT LAYER', fontsize=11, weight='bold', color=colors['input'])
    
    # User behavior inputs
    draw_rounded_box(0.5, 12.2, 4, 1.8, colors['input'])
    ax.text(2.5, 13.6, 'User Behavior', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(2.5, 13.1, '• Screen usage (B, APL)', ha='center', fontsize=8, color='white')
    ax.text(2.5, 12.7, '• App tasks (CPU load)', ha='center', fontsize=8, color='white')
    ax.text(2.5, 12.3, '• Network activity (RF)', ha='center', fontsize=8, color='white')
    
    # Environment inputs
    draw_rounded_box(0.5, 10.0, 4, 1.8, '#2980B9')
    ax.text(2.5, 11.4, 'Environment', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(2.5, 10.9, '• Ambient temp T_amb', ha='center', fontsize=8, color='white')
    ax.text(2.5, 10.5, '• Signal strength S(dBm)', ha='center', fontsize=8, color='white')
    ax.text(2.5, 10.1, '• Charging state', ha='center', fontsize=8, color='white')
    
    # Device parameters
    draw_rounded_box(0.5, 7.8, 4, 1.8, '#8E44AD')
    ax.text(2.5, 9.2, 'Device Parameters', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(2.5, 8.7, '• Battery capacity C_nom', ha='center', fontsize=8, color='white')
    ax.text(2.5, 8.3, '• Thermal mass C_th', ha='center', fontsize=8, color='white')
    ax.text(2.5, 7.9, '• Internal resistance R_int', ha='center', fontsize=8, color='white')
    
    # ==================== LOAD GENERATOR ====================
    ax.text(7, 14.2, 'LOAD GENERATOR', fontsize=11, weight='bold', color=colors['coupling'])
    
    draw_rounded_box(5.5, 10.5, 3.5, 3.2, colors['coupling'])
    ax.text(7.25, 13.3, 'Multi-Source', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(7.25, 12.9, 'Load Model', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(7.25, 12.3, '━━━━━━━━━━━━', ha='center', fontsize=8, color='white')
    ax.text(7.25, 11.8, 'I_load(t) =', ha='center', fontsize=9, color='white')
    ax.text(7.25, 11.3, 'I_base + I_screen', ha='center', fontsize=8, color='white')
    ax.text(7.25, 10.9, '+ I_RF + I_CPU', ha='center', fontsize=8, color='white')
    
    # Arrows from inputs to load generator
    draw_arrow(4.5, 13.1, 5.5, 12.5)
    draw_arrow(4.5, 10.9, 5.5, 11.5)
    draw_arrow(4.5, 8.7, 5.5, 10.8)
    
    # ==================== PHYSICS CORE ====================
    ax.text(12.5, 14.2, 'PHYSICS CORE: Coupled ODE System', fontsize=11, weight='bold', color=colors['physics_core'])
    
    # Main physics frame
    physics_frame = FancyBboxPatch((9.5, 6.5), 7.5, 7.2,
                                   boxstyle="round,pad=0.03,rounding_size=0.2",
                                   facecolor=colors['dark'], edgecolor='white',
                                   linewidth=3, alpha=0.15)
    ax.add_patch(physics_frame)
    
    # State equation header
    draw_rounded_box(10, 12.5, 6.5, 0.9, '#34495E')
    ax.text(13.25, 13.1, 'State: x(t) = [SOC, T, V, SOH]ᵀ', ha='center', 
           fontsize=9, weight='bold', color='white')
    ax.text(13.25, 12.7, 'ẋ = f(x, u, θ)', ha='center', fontsize=9, color='#F1C40F')
    
    # SOC submodel
    draw_rounded_box(10, 10.5, 3, 1.7, colors['physics_core'])
    ax.text(11.5, 11.85, 'SOC Dynamics', ha='center', fontsize=9, weight='bold', color='white')
    ax.text(11.5, 11.35, '━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(11.5, 10.9, 'dSOC/dt =', ha='center', fontsize=8, color='white')
    ax.text(11.5, 10.5, '-I(t)/C_eff', ha='center', fontsize=8, color='white')
    
    # Thermal submodel
    draw_rounded_box(13.5, 10.5, 3, 1.7, colors['thermal'])
    ax.text(15, 11.85, 'Thermal Model', ha='center', fontsize=9, weight='bold', color='white')
    ax.text(15, 11.35, '━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(15, 10.9, 'C_th·dT/dt =', ha='center', fontsize=8, color='white')
    ax.text(15, 10.5, 'I²R - Q_conv', ha='center', fontsize=8, color='white')
    
    # Voltage submodel
    draw_rounded_box(10, 8.3, 3, 1.7, '#9B59B6')
    ax.text(11.5, 9.65, 'Voltage Model', ha='center', fontsize=9, weight='bold', color='white')
    ax.text(11.5, 9.15, '━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(11.5, 8.7, 'V = OCV(SOC)', ha='center', fontsize=8, color='white')
    ax.text(11.5, 8.3, '- IR - η', ha='center', fontsize=8, color='white')
    
    # Aging submodel
    draw_rounded_box(13.5, 8.3, 3, 1.7, colors['aging'])
    ax.text(15, 9.65, 'Aging Kinetics', ha='center', fontsize=9, weight='bold', color='white')
    ax.text(15, 9.15, '━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(15, 8.7, 'Ḋ = |I|·exp(·)', ha='center', fontsize=8, color='white')
    ax.text(15, 8.3, '·(1+γV_stress)', ha='center', fontsize=8, color='white')
    
    # Health score
    draw_rounded_box(10, 6.7, 6.5, 1.3, colors['output'])
    ax.text(13.25, 7.65, 'Health Score Integration', ha='center', fontsize=9, weight='bold', color='white')
    ax.text(13.25, 7.15, 'HS = 100·exp(-∫Ḋdt / D_ref)  →  0-100 scale', ha='center', fontsize=8, color='white')
    
    # Coupling arrows within physics core
    draw_bidirectional(13, 11.35, 13.5, 11.35, color='white', lw=1.5)  # SOC-Thermal
    draw_bidirectional(11.5, 10.5, 11.5, 10.0, color='white', lw=1.5)  # SOC-Voltage
    draw_bidirectional(15, 10.5, 15, 10.0, color='white', lw=1.5)      # Thermal-Aging
    draw_bidirectional(13, 9.15, 13.5, 9.15, color='white', lw=1.5)    # Voltage-Aging
    
    # Arrow from load generator to physics core
    draw_arrow(9, 12, 10, 11.35, color=colors['coupling'], lw=2.5)
    ax.text(9.2, 12.3, 'I(t)', fontsize=9, weight='bold', color=colors['coupling'])
    
    # ==================== OUTPUT LAYER ====================
    ax.text(19.5, 14.2, 'OUTPUT LAYER', fontsize=11, weight='bold', color=colors['output'])
    
    # Remaining time
    draw_rounded_box(18, 11.5, 4, 1.7, colors['output'])
    ax.text(20, 12.85, 'Discharge Time', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(20, 12.35, '━━━━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(20, 11.9, 't_remain prediction', ha='center', fontsize=8, color='white')
    ax.text(20, 11.5, 'for SOC → SOC_min', ha='center', fontsize=8, color='white')
    
    # Health assessment  
    draw_rounded_box(18, 9.3, 4, 1.7, '#1ABC9C')
    ax.text(20, 10.65, 'Health Assessment', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(20, 10.15, '━━━━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(20, 9.7, 'SOH estimation', ha='center', fontsize=8, color='white')
    ax.text(20, 9.3, 'Cycle life prediction', ha='center', fontsize=8, color='white')
    
    # Optimization output
    draw_rounded_box(18, 7.1, 4, 1.7, colors['optim'])
    ax.text(20, 8.45, 'Optimization', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(20, 7.95, '━━━━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(20, 7.5, 'Pareto-optimal', ha='center', fontsize=8, color='white')
    ax.text(20, 7.1, 'strategies', ha='center', fontsize=8, color='white')
    
    # Arrows from physics to outputs
    draw_arrow(17, 11.0, 18, 12.1)
    draw_arrow(17, 9.5, 18, 10.0)
    draw_arrow(17, 7.5, 18, 7.9)
    
    # ==================== FEEDBACK & CONTROL ====================
    ax.text(12.5, 5.8, 'FEEDBACK & OPTIMIZATION LOOP', fontsize=11, weight='bold', color=colors['optim'])
    
    # Pareto optimization block
    draw_rounded_box(7, 3.5, 5, 2, colors['optim'])
    ax.text(9.5, 5.15, 'Pareto Optimization', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(9.5, 4.6, '━━━━━━━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(9.5, 4.15, 'max [Utility, -Damage]', ha='center', fontsize=8, color='white')
    ax.text(9.5, 3.75, 'Monte Carlo sampling', ha='center', fontsize=8, color='white')
    
    # Sensitivity analysis
    draw_rounded_box(12.5, 3.5, 5, 2, '#E74C3C')
    ax.text(15, 5.15, 'Sensitivity Analysis', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(15, 4.6, '━━━━━━━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(15, 4.15, '∇D(V,T) gradient field', ha='center', fontsize=8, color='white')
    ax.text(15, 3.75, 'Parameter influence', ha='center', fontsize=8, color='white')
    
    # Feedback arrows
    draw_arrow(9.5, 5.5, 9.5, 6.5, color=colors['optim'], lw=2)
    draw_arrow(15, 5.5, 15, 6.5, color='#E74C3C', lw=2)
    draw_arrow(12, 4.5, 12.5, 4.5)
    
    # Control feedback loop
    draw_arrow(22, 9.0, 22, 4.5, color=colors['optim'], lw=1.5, rad=0)
    draw_arrow(22, 4.5, 17.5, 4.5, color=colors['optim'], lw=1.5, rad=0)
    ax.text(22.3, 6.75, 'Control', fontsize=8, color=colors['optim'], rotation=90)
    ax.text(22.3, 6.25, 'Feedback', fontsize=8, color=colors['optim'], rotation=90)
    
    # ==================== DEVICE GENERALIZATION ====================
    ax.text(2.5, 5.8, 'DEVICE GENERALIZATION', fontsize=11, weight='bold', color=colors['device'])
    
    draw_rounded_box(0.5, 3.5, 5.5, 2, colors['device'])
    ax.text(3.25, 5.15, 'Cross-Device Scaling', ha='center', fontsize=10, weight='bold', color='white')
    ax.text(3.25, 4.6, '━━━━━━━━━━━━━━━', ha='center', fontsize=7, color='white')
    ax.text(3.25, 4.15, 'θ_target = F(θ_base, λ)', ha='center', fontsize=8, color='white')
    ax.text(3.25, 3.75, 'Earbuds → Laptop', ha='center', fontsize=8, color='white')
    
    draw_arrow(6, 4.5, 7, 4.5)
    
    # ==================== LEGEND ====================
    legend_y = 2.0
    ax.text(1, legend_y + 0.8, 'LEGEND:', fontsize=10, weight='bold', color=colors['dark'])
    
    # Legend items
    legend_items = [
        (colors['input'], 'Input Variables'),
        (colors['coupling'], 'Load Model'),
        (colors['physics_core'], 'Electrochemical'),
        (colors['thermal'], 'Thermal'),
        (colors['aging'], 'Aging'),
        (colors['output'], 'Outputs'),
        (colors['optim'], 'Optimization'),
        (colors['device'], 'Generalization')
    ]
    
    for i, (color, label) in enumerate(legend_items):
        x = 3 + (i % 4) * 5
        y = legend_y + 0.3 if i < 4 else legend_y - 0.3
        rect = Rectangle((x, y - 0.15), 0.4, 0.3, facecolor=color, edgecolor='white', linewidth=1)
        ax.add_patch(rect)
        ax.text(x + 0.5, y, label, fontsize=8, va='center', color=colors['dark'])
    
    # Coupling annotation
    ax.text(12, 1.2, '↔ Bidirectional Coupling    →  Unidirectional Flow',
           ha='center', fontsize=9, color='#7F8C8D', style='italic')
    
    # Copyright
    ax.text(12, 0.5, '© MCM 2026 | Behavior-Physics Coupled Continuous-Time Battery Model Architecture',
           ha='center', fontsize=9, color='#95A5A6', style='italic')
    
    plt.tight_layout()
    return fig

# Generate and save
fig = create_architecture_diagram()
fig.savefig('/workspace/battery_model_architecture.png', dpi=300, 
            bbox_inches='tight', facecolor='white', edgecolor='none')
fig.savefig('/workspace/battery_model_architecture.pdf', 
            bbox_inches='tight', facecolor='white', edgecolor='none')
print("Architecture diagram saved as battery_model_architecture.png/.pdf")

plt.close()
