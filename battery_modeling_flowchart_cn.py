# -*- coding: utf-8 -*-
"""
MCM 2026 Problem A: 智能手机电池耗电建模
科学工作流程图 (中文版)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
import matplotlib.lines as mlines
import numpy as np

# 设置字体
plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def create_detailed_flowchart():
    """创建详细的SCI级工作流程图"""
    
    fig, ax = plt.subplots(1, 1, figsize=(22, 30))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 30)
    ax.axis('off')
    
    # 专业科学配色方案
    colors = {
        'title': '#1B2838',
        'problem': '#2C3E50',
        'physics': '#C0392B',
        'thermal': '#E67E22',
        'aging': '#8E44AD',
        'optim': '#16A085',
        'device': '#2980B9',
        'result': '#27AE60',
        'recommend': '#F39C12',
        'arrow': '#34495E',
        'bg_light': '#ECF0F1',
        'border': '#7F8C8D'
    }
    
    def draw_box(x, y, w, h, color, texts, fontsize=9, header=None, header_size=10):
        """绘制带标题的圆角矩形框"""
        box = FancyBboxPatch((x, y), w, h,
                            boxstyle="round,pad=0.02,rounding_size=0.2",
                            facecolor=color, edgecolor='white',
                            linewidth=2.5, alpha=0.92)
        ax.add_patch(box)
        
        if header:
            ax.text(x + w/2, y + h - 0.35, header,
                   ha='center', va='top', fontsize=header_size,
                   color='white', weight='bold')
            # 分隔线
            ax.plot([x + 0.2, x + w - 0.2], [y + h - 0.55, y + h - 0.55], 
                   color='white', linewidth=1, alpha=0.6)
            text_y = y + h - 0.7
        else:
            text_y = y + h - 0.3
            
        for i, text in enumerate(texts):
            ax.text(x + 0.25, text_y - i*0.35, text,
                   ha='left', va='top', fontsize=fontsize,
                   color='white')
    
    def draw_arrow(x1, y1, x2, y2, style='->', color=None, lw=2):
        """绘制箭头"""
        c = color if color else colors['arrow']
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle=style, color=c, lw=lw))
    
    def draw_process_arrow(x1, y1, x2, y2):
        """绘制流程箭头"""
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='-|>', color='#2C3E50', lw=3,
                                  mutation_scale=15))
    
    # ==================== 标题区域 ====================
    # 主标题框
    title_box = FancyBboxPatch((1, 28.2), 20, 1.5,
                               boxstyle="round,pad=0.05,rounding_size=0.3",
                               facecolor=colors['title'], edgecolor='white',
                               linewidth=3)
    ax.add_patch(title_box)
    
    ax.text(11, 29.25, 'MCM 2026 Problem A: Smartphone Battery Discharge Modeling',
           ha='center', va='center', fontsize=16, weight='bold', color='white')
    ax.text(11, 28.65, 'Behavior-Physics Coupled Continuous-Time Mathematical Framework',
           ha='center', va='center', fontsize=12, color='#BDC3C7', style='italic')
    
    # ==================== 第一层：问题分析 ====================
    section_y = 27.0
    
    # 问题输入
    draw_box(1, 25.0, 6.3, 1.8, colors['problem'],
            ['• Nonlinear user-battery coupling',
             '• Multi-objective: Utility vs Longevity', 
             '• Cross-device parameter variance',
             '• Real-world usage scenarios'],
            fontsize=8, header='Problem Analysis', header_size=10)
    
    # 建模要求
    draw_box(8, 25.0, 6.3, 1.8, colors['problem'],
            ['• Continuous-time ODE formulation',
             '• Physics-based (not black-box ML)',
             '• Data-supported parameter estimation',
             '• Uncertainty quantification'],
            fontsize=8, header='Modeling Requirements', header_size=10)
    
    # 方法论概述
    draw_box(15, 25.0, 6, 1.8, colors['problem'],
            ['• Electrochemical-Thermal coupling',
             '• Arrhenius aging kinetics',
             '• Pareto multi-objective optimization',
             '• Parameter scaling framework'],
            fontsize=8, header='Methodology Overview', header_size=10)
    
    # ==================== 第二层：物理映射 ====================
    draw_process_arrow(11, 25.0, 11, 24.5)
    
    ax.text(1.5, 24.3, 'STAGE 1: Behavior-to-Physics Mapping', fontsize=11, 
           weight='bold', color=colors['physics'])
    
    # 用户行为解耦
    draw_box(1, 21.4, 6.5, 2.6, colors['physics'],
            ['User Behavior Decomposition:',
             '',
             'Abstract Actions → Physical Vectors',
             '  • I_load: Current load vector',
             '  • T_env: Thermal environment', 
             '  • I_chg: Charging strategy',
             ''],
            fontsize=8, header='Behavior Decoupling', header_size=10)
    
    # 场景负载生成器
    draw_box(8, 21.4, 6.5, 2.6, '#E74C3C',
            ['Multi-source Stochastic Process:',
             '',
             'I_load(t) = I_base + α·B·APL(t)',
             '          + β_RF·10^(-S/10)',
             '          + I_CPU(Task)',
             '',
             'APL: Avg Pixel Level (0.15-0.85)'],
            fontsize=8, header='Scenario Load Generator', header_size=10)
    
    # 热管理模型
    draw_box(15, 21.4, 6, 2.6, colors['thermal'],
            ['Adaptive Charging Control:',
             '',
             'I_chg = min{I_max, P/V, Throttle(T)}',
             '',
             'Throttle(T_core):',
             '  T > T_th → Current decay',
             '  Prevents thermal runaway'],
            fontsize=8, header='Thermal Management', header_size=10)
    
    draw_arrow(7.5, 22.7, 8, 22.7)
    draw_arrow(14.5, 22.7, 15, 22.7)
    
    # ==================== 第三层：核心物理模型 ====================
    draw_process_arrow(11, 21.4, 11, 20.9)
    
    ax.text(1.5, 20.6, 'STAGE 2: Continuous-Time Electrochemical-Thermal-Aging Model', 
           fontsize=11, weight='bold', color=colors['physics'])
    
    # 主模型框架背景
    frame_box = FancyBboxPatch((1, 15.8), 20, 4.5,
                               boxstyle="round,pad=0.03,rounding_size=0.2",
                               facecolor='#2C3E50', edgecolor='white',
                               linewidth=2, alpha=0.15)
    ax.add_patch(frame_box)
    
    # 状态方程
    ax.text(11, 20.0, 'State Vector: x(t) = [SOC(t), T(t), V(t), SOH(t)]ᵀ',
           ha='center', va='center', fontsize=10, weight='bold',
           color='white', style='italic',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='#34495E', alpha=0.95))
    
    # SOC动力学
    draw_box(1.2, 17.8, 4.3, 1.8, '#C0392B',
            ['Charge Dynamics:',
             '',
             'dSOC/dt = -I(t) / C_eff(T, SOH)',
             '',
             'C_eff: Temperature & aging',
             '       dependent capacity'],
            fontsize=7.5, header='SOC Model', header_size=9)
    
    # 热动力学
    draw_box(5.8, 17.8, 4.6, 1.8, colors['thermal'],
            ['Heat Transfer:',
             '',
             'C_th·dT/dt = I²R + P_joule',
             '           - (T-T_amb)/R_th',
             '',
             'Joule heating + convection'],
            fontsize=7.5, header='Thermal Model', header_size=9)
    
    # 电压模型
    draw_box(10.7, 17.8, 4.5, 1.8, '#9B59B6',
            ['Terminal Voltage:',
             '',
             'V(t) = OCV(SOC)',
             '     - I·R_int(T,SOH)',
             '     - η(I,T)',
             ''],
            fontsize=7.5, header='Voltage Model', header_size=9)
    
    # 老化动力学
    draw_box(15.5, 17.8, 5.3, 1.8, '#8E44AD',
            ['Damage Kinetics:',
             '',
             'Ḋ = |I|·exp(E_a/R·(1/T_ref-1/T))',
             '    · (1 + γ(V - V_th)⁺)',
             '',
             '↑Throughput ↑Arrhenius ↑V-stress'],
            fontsize=7.5, header='Aging Model', header_size=9)
    
    # 耦合箭头
    draw_arrow(5.5, 18.7, 5.8, 18.7, color='white')
    draw_arrow(10.4, 18.7, 10.7, 18.7, color='white')
    draw_arrow(15.2, 18.7, 15.5, 18.7, color='white')
    
    # 健康评分系统
    draw_box(1.2, 16.0, 9.5, 1.5, '#27AE60',
            ['Cumulative Health Scoring:',
             'D_total = ∫₀ᵀ Ḋ(t) dt    →    HS = 100·exp(-D_total/D_ref)',
             'Nonlinear mapping: Short high-risk events cause irreversible damage'],
            fontsize=8, header='Health Score (0-100)', header_size=9)
    
    # 耦合反馈
    draw_box(11, 16.0, 9.8, 1.5, '#16A085',
            ['Coupled Feedback Mechanisms:',
             'SOH↓ → C_eff↓ → faster SOC drop | T↑ → R_int↑ → more heat generation',
             'Forms positive feedback loop accelerating degradation under stress'],
            fontsize=8, header='Multi-Physics Coupling', header_size=9)
    
    # ==================== 第四层：多目标优化 ====================
    draw_process_arrow(11, 15.8, 11, 15.3)
    
    ax.text(1.5, 15.0, 'STAGE 3: Multi-Objective Pareto Optimization', 
           fontsize=11, weight='bold', color=colors['optim'])
    
    # 优化公式化
    draw_box(1, 12.5, 6.5, 2.2, colors['optim'],
            ['Bi-objective Formulation:',
             '',
             'max F = [Utility(θ), -D_total(θ)]',
             '',
             'Constraints:',
             '  T_core(t) ≤ T_safe  ∀t',
             '  SOC(t) ≥ SOC_min'],
            fontsize=8, header='Optimization Problem', header_size=10)
    
    # 决策变量
    draw_box(8, 12.5, 6.5, 2.2, '#1ABC9C',
            ['Decision Variables θ:',
             '',
             '• V_limit: Charge cutoff voltage',
             '• I_max: Max charging current',
             '• B: Screen brightness coefficient',
             '• T_throttle: Thermal threshold',
             '• β_refresh: Display refresh rate'],
            fontsize=8, header='Control Parameters', header_size=10)
    
    # 求解方法
    draw_box(15, 12.5, 6, 2.2, '#3498DB',
            ['Solution Approach:',
             '',
             '• Monte Carlo: N=2000 samples',
             '• 24h digital twin simulation',
             '• Non-dominated sorting',
             '• Pareto frontier extraction',
             '• Trade-off analysis'],
            fontsize=8, header='Pareto Frontier', header_size=10)
    
    draw_arrow(7.5, 13.6, 8, 13.6)
    draw_arrow(14.5, 13.6, 15, 13.6)
    
    # ==================== 第五层：数值方法 ====================
    draw_process_arrow(11, 12.5, 11, 12.0)
    
    ax.text(1.5, 11.7, 'STAGE 4: Numerical Methods & Sensitivity Analysis', 
           fontsize=11, weight='bold', color='#8E44AD')
    
    # 数值积分
    draw_box(1, 9.5, 6.5, 1.9, '#8E44AD',
            ['Stiff ODE Integration:',
             '',
             'Forward Euler with adaptive Δt',
             'x_{k+1} = x_k + f(x_k, u_k)·Δt',
             'Δt: 300s → 1s (spike detection)'],
            fontsize=8, header='Time Integration', header_size=10)
    
    # 灵敏度场
    draw_box(8, 9.5, 6.5, 1.9, '#9B59B6',
            ['Damage Sensitivity Field:',
             '',
             '∇D(V,T) = [∂D/∂V, ∂D/∂T]',
             'Domain: V∈[3.7,4.4], T∈[20,55]',
             'Central difference computation'],
            fontsize=8, header='Gradient Analysis', header_size=10)
    
    # 不确定性
    draw_box(15, 9.5, 6, 1.9, '#E74C3C',
            ['Uncertainty Quantification:',
             '',
             '• Parameter variance propagation',
             '• Scenario sensitivity bounds',
             '• Model validity regions'],
            fontsize=8, header='UQ Framework', header_size=10)
    
    draw_arrow(7.5, 10.45, 8, 10.45)
    draw_arrow(14.5, 10.45, 15, 10.45)
    
    # ==================== 第六层：设备泛化 ====================
    draw_process_arrow(11, 9.5, 11, 9.0)
    
    ax.text(1.5, 8.7, 'STAGE 5: Cross-Device Generalization Framework', 
           fontsize=11, weight='bold', color=colors['device'])
    
    # 参数缩放
    draw_box(1, 6.0, 6.5, 2.4, colors['device'],
            ['Physics-based Scaling Laws:',
             '',
             'Capacity: C_pack = N_p·C_cell',
             'Voltage: V_pack = N_s·V_cell',
             'Resistance: R = (N_s/N_p)·R_cell',
             'Thermal: C_th∝m, R_th∝1/A',
             ''],
            fontsize=8, header='Parameter Scaling', header_size=10)
    
    # 设备谱
    draw_box(8, 6.0, 6.5, 2.4, '#3498DB',
            ['Device Spectrum:',
             '',
             'TWS Earbuds: 50mAh, T-sensitive',
             'Smart Watch: 300mAh, pulse load',
             'Smartphone: 4500mAh (baseline)',
             'Tablet: 8000mAh, display-dominant',
             'Laptop: 60Wh, calendar aging'],
            fontsize=8, header='Coverage Range', header_size=10)
    
    # 极端工况
    draw_box(15, 6.0, 6, 2.4, colors['thermal'],
            ['Extreme Cases:',
             '',
             'Laptop (always plugged):',
             '  D = w_V·exp(α(V-V_th)) + D_idle',
             '',
             'Drone (high C-rate 5-20C):',
             '  D = w_M·(1+C_rate^β)·|I|'],
            fontsize=8, header='Special Modeling', header_size=10)
    
    draw_arrow(7.5, 7.2, 8, 7.2)
    draw_arrow(14.5, 7.2, 15, 7.2)
    
    # ==================== 第七层：结果与建议 ====================
    draw_process_arrow(11, 6.0, 11, 5.5)
    
    ax.text(1.5, 5.2, 'STAGE 6: Simulation Results & Practical Recommendations', 
           fontsize=11, weight='bold', color=colors['result'])
    
    # 数字孪生结果
    draw_box(1, 2.6, 6.5, 2.3, colors['result'],
            ['24h Digital Twin Results:',
             '',
             '• Peak temp reduction: -8°C',
             '• Avoided V>4.3V stress zone',
             '• Health score: +15.4 pts/day',
             '• Projected: +40% cycle life'],
            fontsize=8, header='Validation Results', header_size=10)
    
    # 用户建议
    draw_box(8, 2.6, 6.5, 2.3, colors['recommend'],
            ['User Recommendations:',
             '',
             'HIGH: WiFi>Cell (50-70% save)',
             '      Power-save mode (40-60%)',
             '      Dark mode OLED (35-50%)',
             'MED:  Disable unused GPS/BLE',
             '      Limit background refresh'],
            fontsize=8, header='User Guidelines', header_size=10)
    
    # OS策略
    draw_box(15, 2.6, 6, 2.3, '#D35400',
            ['OS-Level Strategies:',
             '',
             '• SOH-adaptive charging',
             '• Thermal-aware throttling',
             '• Predictive sync suspension',
             '• 80% shallow charge option',
             '• State-aware DVFS'],
            fontsize=8, header='System Optimization', header_size=10)
    
    draw_arrow(7.5, 3.75, 8, 3.75)
    draw_arrow(14.5, 3.75, 15, 3.75)
    
    # ==================== 底部：核心方程汇总 ====================
    summary_box = FancyBboxPatch((1, 0.4), 20, 1.8,
                                 boxstyle="round,pad=0.03,rounding_size=0.2",
                                 facecolor='#2C3E50', edgecolor='white',
                                 linewidth=2, alpha=0.95)
    ax.add_patch(summary_box)
    
    ax.text(11, 1.9, 'CORE GOVERNING EQUATIONS', fontsize=11, weight='bold', 
           ha='center', color='white')
    
    eq1 = 'SOC: dSOC/dt = -I(t)/C_eff(T,SOH)'
    eq2 = 'Thermal: C_th·dT/dt = I²R - (T-T_amb)/R_th'
    eq3 = 'Aging: Ḋ = |I|·exp(E_a/R·ΔT⁻¹)·(1+γ(V-V_th)⁺)'
    
    ax.text(11, 1.35, f'{eq1}    |    {eq2}', 
           ha='center', fontsize=9, color='#ECF0F1')
    ax.text(11, 0.85, eq3,
           ha='center', fontsize=9, color='#F1C40F', weight='bold')
    
    ax.text(11, 0.3, '© MCM 2026 | Continuous-Time Behavior-Physics Coupled Battery Model',
           ha='center', fontsize=8, color='#7F8C8D', style='italic')
    
    plt.tight_layout()
    return fig

# 生成并保存流程图
fig = create_detailed_flowchart()
fig.savefig('/workspace/battery_modeling_flowchart_detailed.png', dpi=300, 
            bbox_inches='tight', facecolor='white', edgecolor='none')
fig.savefig('/workspace/battery_modeling_flowchart_detailed.pdf', 
            bbox_inches='tight', facecolor='white', edgecolor='none')
print("Detailed flowchart saved as battery_modeling_flowchart_detailed.png/.pdf")

plt.close()
