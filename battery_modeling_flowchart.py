# -*- coding: utf-8 -*-
"""
MCM 2026 Problem A: Smartphone Battery Discharge Modeling
Scientific Workflow Flowchart
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import matplotlib.lines as mlines
import numpy as np

# Set up Chinese font support
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def create_sci_flowchart():
    """Create a comprehensive SCI-level workflow flowchart for battery modeling"""
    
    fig, ax = plt.subplots(1, 1, figsize=(20, 28))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 28)
    ax.axis('off')
    
    # Color scheme - professional scientific palette
    colors = {
        'title': '#1a1a2e',
        'problem': '#16213e',
        'input': '#0f3460',
        'model': '#e94560',
        'submodel': '#ff6b6b',
        'method': '#4ecdc4',
        'output': '#45b7d1',
        'result': '#96ceb4',
        'recommendation': '#ffeaa7',
        'arrow': '#2d3436',
        'text': '#2d3436',
        'border': '#636e72'
    }
    
    def draw_rounded_box(x, y, width, height, color, text, fontsize=10, 
                         text_color='white', alpha=0.9, bold=False):
        """Draw a rounded rectangle box with text"""
        box = FancyBboxPatch((x, y), width, height,
                            boxstyle="round,pad=0.03,rounding_size=0.3",
                            facecolor=color, edgecolor=colors['border'],
                            linewidth=2, alpha=alpha)
        ax.add_patch(box)
        weight = 'bold' if bold else 'normal'
        ax.text(x + width/2, y + height/2, text,
               ha='center', va='center', fontsize=fontsize,
               color=text_color, weight=weight, wrap=True)
        return box
    
    def draw_arrow(x1, y1, x2, y2, style='->'):
        """Draw an arrow between two points"""
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle=style, color=colors['arrow'],
                                  lw=2, connectionstyle="arc3,rad=0"))
    
    def draw_curved_arrow(x1, y1, x2, y2, rad=0.2):
        """Draw a curved arrow"""
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color=colors['arrow'],
                                  lw=1.5, connectionstyle=f"arc3,rad={rad}"))
    
    # ==================== TITLE ====================
    ax.text(10, 27.3, 'MCM 2026 Problem A: Smartphone Battery Discharge Modeling',
           ha='center', va='center', fontsize=18, weight='bold', color=colors['title'])
    ax.text(10, 26.7, 'Behavior-Physics Coupled Continuous-Time Mathematical Framework',
           ha='center', va='center', fontsize=14, style='italic', color=colors['problem'])
    
    # Horizontal separator
    ax.plot([1, 19], [26.3, 26.3], color=colors['border'], linewidth=2)
    
    # ==================== SECTION 1: PROBLEM ANALYSIS ====================
    ax.text(1.5, 25.8, '1. PROBLEM ANALYSIS', fontsize=12, weight='bold', color=colors['problem'])
    
    # Problem input box
    draw_rounded_box(1, 24.2, 8, 1.4, colors['problem'], 
                    'Core Challenge:\n• Nonlinear coupling between user behavior & battery degradation\n'
                    '• Multi-objective optimization: User utility vs Battery longevity\n'
                    '• Cross-device generalization with varying physical parameters',
                    fontsize=8, text_color='white')
    
    # Requirements box
    draw_rounded_box(10, 24.2, 8.5, 1.4, colors['input'],
                    'Model Requirements:\n• Continuous-time differential equations (not discrete ML)\n'
                    '• Physics-based parameter estimation & validation\n'
                    '• Sensitivity analysis & uncertainty quantification',
                    fontsize=8, text_color='white')
    
    # ==================== SECTION 2: MODEL FRAMEWORK ====================
    ax.text(1.5, 23.5, '2. BEHAVIOR-PHYSICS COUPLING MODEL', fontsize=12, weight='bold', color=colors['model'])
    
    # User behavior mapping
    draw_rounded_box(1, 21.3, 5.5, 1.8, colors['model'],
                    'User Behavior Physical Mapping\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    '• Current Load Vector: I_load(t)\n'
                    '• Thermal Environment: T_env(t)\n'
                    '• Charging Strategy: I_chg(t)',
                    fontsize=8, text_color='white', bold=True)
    
    # Scenario load generator
    draw_rounded_box(7, 21.3, 5.5, 1.8, colors['submodel'],
                    'Scenario-based Load Generator\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    'I_load = I_base + α_screen·B·APL\n'
                    '         + β_RF·10^(-S/10) + I_CPU(Task)',
                    fontsize=8, text_color='white')
    
    # Thermal management
    draw_rounded_box(13, 21.3, 5.5, 1.8, colors['submodel'],
                    'Dynamic Charging & Thermal Mgmt\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    'I_chg = min(I_max, P_adapter/V,\n'
                    '            Throttle(T_core))\n'
                    'Thermal throttling when T > T_th',
                    fontsize=8, text_color='white')
    
    # Arrows from behavior mapping
    draw_arrow(6.5, 22.2, 7, 22.2)
    draw_arrow(12.5, 22.2, 13, 22.2)
    
    # ==================== SECTION 3: CORE PHYSICS MODEL ====================
    ax.text(1.5, 20.6, '3. CONTINUOUS-TIME ELECTROCHEMICAL-THERMAL MODEL', fontsize=12, weight='bold', color=colors['model'])
    
    # Main physics model box
    draw_rounded_box(1, 17.2, 17.5, 3.2, '#2d3436',
                    '', fontsize=9, text_color='white', alpha=0.95)
    
    # Sub-components inside the main box
    # SOC Model
    draw_rounded_box(1.3, 19.2, 5.3, 1, '#e74c3c',
                    'State of Charge (SOC)\n'
                    'dSOC/dt = -I(t) / C_eff(T, SOH)',
                    fontsize=8, text_color='white')
    
    # Thermal Model  
    draw_rounded_box(7, 19.2, 5.3, 1, '#e67e22',
                    'Thermal Dynamics\n'
                    'C_th·dT/dt = I²R + P_joule - (T-T_amb)/R_th',
                    fontsize=8, text_color='white')
    
    # Voltage Model
    draw_rounded_box(12.7, 19.2, 5.5, 1, '#9b59b6',
                    'Terminal Voltage\n'
                    'V(t) = OCV(SOC) - I·R_int - η(I,T)',
                    fontsize=8, text_color='white')
    
    # Aging Model
    draw_rounded_box(1.3, 17.5, 8, 1.5, '#c0392b',
                    'Aging Kinetics (Damage Rate)\n'
                    '━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n'
                    'Ḋ(t) = |I| · exp(E_a/R · (1/T_ref - 1/T)) · (1 + γ(V - V_th)⁺)\n'
                    '         ↑Throughput    ↑Arrhenius Factor    ↑Voltage Stress',
                    fontsize=8, text_color='white')
    
    # Health Score
    draw_rounded_box(9.7, 17.5, 8.5, 1.5, '#27ae60',
                    'Cumulative Health Scoring System\n'
                    '━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n'
                    'D_total = ∫₀ᵀ Ḋ(t) dt\n'
                    'HS = 100 · exp(-D_total / D_ref)  →  Score: 0-100',
                    fontsize=8, text_color='white')
    
    # Coupling arrows inside
    draw_arrow(6.6, 19.7, 7, 19.7)
    draw_arrow(12.3, 19.7, 12.7, 19.7)
    draw_curved_arrow(9.3, 18.25, 9.7, 18.25, 0)
    
    # State vector annotation
    ax.text(10, 20.55, 'State Vector: x(t) = [SOC(t), T(t), V(t), SOH(t)]ᵀ',
           ha='center', va='center', fontsize=9, weight='bold', 
           color='white', style='italic',
           bbox=dict(boxstyle='round', facecolor='#34495e', alpha=0.8))
    
    # ==================== SECTION 4: MULTI-OBJECTIVE OPTIMIZATION ====================
    ax.text(1.5, 16.6, '4. MULTI-OBJECTIVE PARETO OPTIMIZATION', fontsize=12, weight='bold', color=colors['method'])
    
    # Optimization formulation
    draw_rounded_box(1, 14.3, 6, 2.1, colors['method'],
                    'Optimization Formulation\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    'Maximize: F = [Utility(θ), -D_total(θ)]\n'
                    'Subject to:\n'
                    '  • T_core ≤ T_safe\n'
                    '  • SOC ≥ SOC_min',
                    fontsize=8, text_color='white')
    
    # Decision variables
    draw_rounded_box(7.5, 14.3, 5.5, 2.1, '#3498db',
                    'Decision Variables θ\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    '• V_limit: Charge cutoff voltage\n'
                    '• B: Screen brightness\n'
                    '• T_throttle: Thermal threshold\n'
                    '• I_max: Max charging current',
                    fontsize=8, text_color='white')
    
    # Pareto frontier
    draw_rounded_box(13.5, 14.3, 5, 2.1, '#1abc9c',
                    'Pareto Frontier Analysis\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    '• Monte Carlo: N=2000 samples\n'
                    '• Non-dominated sorting\n'
                    '• 5% utility loss → 60% damage\n'
                    '  reduction achievable',
                    fontsize=8, text_color='white')
    
    # Arrows
    draw_arrow(7, 15.35, 7.5, 15.35)
    draw_arrow(13, 15.35, 13.5, 15.35)
    
    # ==================== SECTION 5: NUMERICAL SOLUTION ====================
    ax.text(1.5, 13.6, '5. NUMERICAL SOLUTION METHODS', fontsize=12, weight='bold', color='#8e44ad')
    
    # Numerical integration
    draw_rounded_box(1, 11.5, 5.8, 1.9, '#8e44ad',
                    'Coupled ODE Integration\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    'Forward Euler: x_{k+1} = x_k + f(x_k,u_k)·Δt\n'
                    'Δt = 300s (adaptive to 1s for spikes)',
                    fontsize=8, text_color='white')
    
    # Monte Carlo
    draw_rounded_box(7.3, 11.5, 5.4, 1.9, '#9b59b6',
                    'Monte Carlo Sampling\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    '• Strategy space: [V_limit, I_max, β]\n'
                    '• 24h digital twin simulation\n'
                    '• Compute [Utility, Damage] pairs',
                    fontsize=8, text_color='white')
    
    # Sensitivity gradient
    draw_rounded_box(13.2, 11.5, 5.3, 1.9, '#e74c3c',
                    'Sensitivity Field Analysis\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    '∇D(V,T) = [∂D/∂V, ∂D/∂T]\n'
                    'Central difference on Ω = [3.7-4.4V]\n'
                    '                         × [20-55°C]',
                    fontsize=8, text_color='white')
    
    # Arrows
    draw_arrow(6.8, 12.45, 7.3, 12.45)
    draw_arrow(12.7, 12.45, 13.2, 12.45)
    
    # ==================== SECTION 6: CROSS-DEVICE GENERALIZATION ====================
    ax.text(1.5, 10.8, '6. CROSS-DEVICE GENERALIZATION FRAMEWORK', fontsize=12, weight='bold', color='#2980b9')
    
    # Scaling mechanism
    draw_rounded_box(1, 8.5, 6, 2.1, '#2980b9',
                    'Physics-based Parameter Scaling\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    '• Capacity: C_pack = N_p · C_cell\n'
                    '• Voltage: V_pack = N_s · V_cell\n'
                    '• Resistance: R_pack = (N_s/N_p)·R_cell\n'
                    '• Thermal: C_th ∝ mass, R_th ∝ 1/A_surf',
                    fontsize=8, text_color='white')
    
    # Device types
    draw_rounded_box(7.5, 8.5, 5.5, 2.1, '#3498db',
                    'Device Spectrum Coverage\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    '• TWS Earbuds: ~50mAh, 1S1P\n'
                    '• Smart Watch: ~300mAh, sensors\n'
                    '• Smartphone: ~4500mAh, baseline\n'
                    '• Tablet: ~8000mAh, display-dom.\n'
                    '• Laptop: ~60Wh, high-V aging',
                    fontsize=8, text_color='white')
    
    # Special cases
    draw_rounded_box(13.5, 8.5, 5, 2.1, '#e67e22',
                    'Extreme Case Modeling\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    'Laptop: Calendar aging dominant\n'
                    '  D = w_V·exp(α(V-V_th)) + D_idle\n'
                    'Drone: Mechanical stress (5-20C)\n'
                    '  D = w_M·(1+C_rate^β)·|I|',
                    fontsize=8, text_color='white')
    
    # Arrows
    draw_arrow(7, 9.55, 7.5, 9.55)
    draw_arrow(13, 9.55, 13.5, 9.55)
    
    # ==================== SECTION 7: SIMULATION RESULTS ====================
    ax.text(1.5, 7.8, '7. DIGITAL TWIN SIMULATION RESULTS', fontsize=12, weight='bold', color=colors['result'])
    
    # Baseline vs Optimized
    draw_rounded_box(1, 5.7, 5.8, 1.9, '#27ae60',
                    '24h Comparison: Baseline vs Optimized\n'
                    '━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n'
                    '• Peak temperature: -8°C reduction\n'
                    '• Avoid >4.3V high-stress region\n'
                    '• Health score: +15.4 points/day\n'
                    '• Projected: +40% cycle life extension',
                    fontsize=8, text_color='white')
    
    # Key findings
    draw_rounded_box(7.3, 5.7, 5.5, 1.9, '#2ecc71',
                    'Critical Insights\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    '• Charging during gaming: T>42°C crisis\n'
                    '• 80% shallow charge: electrochemical\n'
                    '  "comfort zone" maintained\n'
                    '• Temporal decoupling reduces stress',
                    fontsize=8, text_color='white')
    
    # Sensitivity results
    draw_rounded_box(13.3, 5.7, 5.2, 1.9, '#1abc9c',
                    'Sensitivity Analysis Results\n'
                    '━━━━━━━━━━━━━━━━━━━━━\n'
                    '• High-V: gradient → vertical (T control)\n'
                    '• High-T: gradient → diagonal (both)\n'
                    '• Nonlinear synergy: exp-acceleration\n'
                    '• Laptop: 85% damage from V_limit alone',
                    fontsize=8, text_color='white')
    
    # Arrows
    draw_arrow(6.8, 6.65, 7.3, 6.65)
    draw_arrow(12.8, 6.65, 13.3, 6.65)
    
    # ==================== SECTION 8: RECOMMENDATIONS ====================
    ax.text(1.5, 5.0, '8. OPTIMIZATION STRATEGIES & RECOMMENDATIONS', fontsize=12, weight='bold', color='#d35400')
    
    # User recommendations
    draw_rounded_box(1, 2.8, 6, 2, '#f39c12',
                    'User-Level Recommendations\n'
                    '━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n'
                    'HIGH: Wi-Fi > Cellular (50-70% saving)\n'
                    '      System power-save mode (40-60%)\n'
                    '      Dark mode on OLED (35-50%)\n'
                    'MED:  Disable GPS when unused (100%)\n'
                    '      Limit background refresh (30-50%)',
                    fontsize=7.5, text_color=colors['text'])
    
    # OS-level strategies
    draw_rounded_box(7.5, 2.8, 5.5, 2, '#e67e22',
                    'OS-Level Smart Power Management\n'
                    '━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n'
                    '• Adaptive charging based on SOH\n'
                    '• Thermal-aware CPU/GPU throttling\n'
                    '• Predictive background sync suspend\n'
                    '  (detect high-speed + weak signal)\n'
                    '• State-aware DVFS optimization',
                    fontsize=7.5, text_color='white')
    
    # Battery aging consideration
    draw_rounded_box(13.5, 2.8, 5, 2, '#d35400',
                    'Battery Aging Mitigation\n'
                    '━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n'
                    '• 80% charge limit → minimize V-stress\n'
                    '• Avoid charging + heavy load combo\n'
                    '• Low-temp charging limitation\n'
                    '• Cycle count-based fast-charge decay',
                    fontsize=7.5, text_color='white')
    
    # Arrows
    draw_arrow(7, 3.8, 7.5, 3.8)
    draw_arrow(13, 3.8, 13.5, 3.8)
    
    # ==================== BOTTOM: KEY EQUATIONS SUMMARY ====================
    ax.plot([1, 19], [2.4, 2.4], color=colors['border'], linewidth=2)
    
    ax.text(10, 2.0, 'CORE GOVERNING EQUATIONS', fontsize=11, weight='bold', 
           ha='center', color=colors['title'])
    
    equations_text = (
        'SOC Dynamics: dSOC/dt = -I(t)/C_eff(T,SOH)    |    '
        'Thermal: C_th·dT/dt = I²R - (T-T_amb)/R_th    |    '
        'Damage Rate: Ḋ = |I|·exp(E_a/R·ΔT⁻¹)·(1+γ(V-V_th)⁺)'
    )
    ax.text(10, 1.4, equations_text, ha='center', va='center', fontsize=8,
           color=colors['text'], style='italic',
           bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.8))
    
    # Legend
    ax.text(10, 0.6, '© MCM 2026 Solution | Continuous-Time Behavior-Physics Coupled Battery Model',
           ha='center', va='center', fontsize=9, color=colors['border'], style='italic')
    
    # Add workflow arrows (main flow)
    # Section 1 -> 2
    draw_arrow(10, 24.2, 10, 23.6)
    # Section 2 -> 3
    draw_arrow(10, 21.3, 10, 20.7)
    # Section 3 -> 4
    draw_arrow(10, 17.2, 10, 16.7)
    # Section 4 -> 5
    draw_arrow(10, 14.3, 10, 13.7)
    # Section 5 -> 6
    draw_arrow(10, 11.5, 10, 10.9)
    # Section 6 -> 7
    draw_arrow(10, 8.5, 10, 7.9)
    # Section 7 -> 8
    draw_arrow(10, 5.7, 10, 5.1)
    
    plt.tight_layout()
    return fig

# Create and save the flowchart
fig = create_sci_flowchart()
fig.savefig('/workspace/battery_modeling_flowchart.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
fig.savefig('/workspace/battery_modeling_flowchart.pdf', bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Flowchart saved as battery_modeling_flowchart.png and battery_modeling_flowchart.pdf")

plt.close()
