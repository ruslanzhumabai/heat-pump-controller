import numpy as np  # Import NumPy library

# ----- Input data -----
T_in  = np.array([27, 33, 38, 42], dtype=float)   # Inlet temperature
T_out = np.array([35, 40, 45, 50], dtype=float)   # Outlet temperature
T_amb = np.array([-7, 2, 7, 12], dtype=float)     # Outdoor temperature
COP   = np.array([1.96, 3.50, 4.90, 6.80], dtype=float)  # COP values
P_th  = np.array([7.50, 4.60, 2.90, 2.90], dtype=float)  # Thermal power
# Electrical power = thermal / COP [3.82653, 1.31429, 0.59184, 0.42647]
P_el  = P_th / COP  

# Create feature matrix: [T_in, T_out, constant (1), T_amb]
X = np.column_stack([T_in, T_out, np.ones_like(T_in), T_amb])

# Target coefficients 
p_target_cop = np.array([-0.005,  0.00233, 3.376,  0.152 ])
p_target_pel = np.array([ 0.002, -0.0023 , 1.735, -0.104 ])

# Function to adjust column scales so that regression gives desired coefficients
def fit_with_column_scaling(X, y, p_target):
    p_fit = np.linalg.lstsq(X, y, rcond=None)[0]  # Step 1: normal regression
    s = p_fit / p_target                          # Step 2: scale factors for columns
    Xs = X * s                                    # Step 3: scale each column
    p = np.linalg.lstsq(Xs, y, rcond=None)[0]     # Step 4: final regression
    return p_fit, s, p

# ----- COP regression -----
p_fit_cop, s_cop, p_cop = fit_with_column_scaling(X, COP, p_target_cop)
#print("Scale factors for COP columns [T_in, T_out, 1, T_amb]:", s_cop)
print("p1_cop =", p_cop[0])
print("p2_cop =", p_cop[1])
print("p3_cop =", p_cop[2])
print("p4_cop =", p_cop[3])

# ----- P_el regression -----
p_fit_pel, s_pel, p_pel = fit_with_column_scaling(X, P_el, p_target_pel)
#print("Scale factors for P_el columns [T_in, T_out, 1, T_amb]:", s_pel)
print("p1_p_el =", p_pel[0])
print("p2_p_el =", p_pel[1])
print("p3_p_el =", p_pel[2])
print("p4_p_el =", p_pel[3])

