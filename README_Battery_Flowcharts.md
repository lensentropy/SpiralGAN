# MCM 2026 Problem A: Smartphone Battery Discharge Modeling
## Scientific Workflow Flowcharts

This directory contains professional SCI-level workflow diagrams for the MCM 2026 Problem A solution on smartphone battery discharge modeling.

---

## Generated Diagrams

### 1. `battery_modeling_flowchart.png/pdf`
**Basic Workflow Flowchart**
- 8-stage vertical workflow diagram
- Covers: Problem Analysis → Physics Model → Optimization → Results → Recommendations
- Suitable for paper overview section

### 2. `battery_modeling_flowchart_detailed.png/pdf`
**Detailed Stage-by-Stage Flowchart**
- Comprehensive 6-stage breakdown
- Each stage shows specific equations and methods
- Includes core governing equations at bottom
- Best for methodology section

### 3. `battery_model_architecture.png/pdf`
**Model Architecture Diagram**
- Shows internal structure of the physics model
- Input Layer → Load Generator → Physics Core → Output Layer
- Highlights multi-physics coupling (SOC, Thermal, Voltage, Aging)
- Includes feedback and optimization loops
- Best for model description section

### 4. `battery_complete_framework.png/pdf`
**Complete Solution Framework Overview**
- All-in-one comprehensive diagram
- 7 major components with interconnections
- Problem decomposition to final recommendations
- Core mathematical equations summary
- Best for paper abstract or introduction

---

## Key Model Components

### Continuous-Time ODE System
- **State Vector**: `x(t) = [SOC(t), T(t), V(t), SOH(t)]ᵀ`
- **Governing Equation**: `dx/dt = f(x, u(t), θ)`

### Core Equations
1. **SOC Dynamics**: `dSOC/dt = -I(t) / C_eff(T, SOH)`
2. **Thermal Model**: `C_th · dT/dt = I²R - (T-T_amb)/R_th`
3. **Aging Kinetics**: `Ḋ = |I| · exp(E_a/R · ΔT⁻¹) · (1 + γ(V-V_th)⁺)`
4. **Health Score**: `HS = 100 · exp(-∫Ḋdt / D_ref)`

### Key Results
- Peak temperature reduction: **-8°C**
- Daily health score improvement: **+15.4 points**
- Projected cycle life extension: **+40%**
- Pareto optimization: **5% utility loss → 60% damage reduction**

---

## Usage

### Regenerate Diagrams
```bash
python3 battery_modeling_flowchart.py
python3 battery_modeling_flowchart_cn.py
python3 battery_model_architecture.py
python3 battery_complete_framework.py
```

### Requirements
- Python 3.x
- matplotlib
- numpy

---

## Citation

MCM 2026 Problem A Solution: Behavior-Physics Coupled Continuous-Time Battery Modeling Framework

© 2026 Mathematical Contest in Modeling
